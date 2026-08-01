"""
Utility functions for MicroGPT training.
Contains learning rate scheduling, checkpointing, and profiling helpers.
"""

import os
import math
import time
import torch
import torch.profiler
from safetensors.torch import save_model, load_model


# ============================================================================
# Learning Rate Scheduler
# ============================================================================

def get_learning_rate(step: int, config) -> float:
    """
    Cosine decay learning rate with linear warmup.
    
    Phases:
        1. Warmup (0 -> warmup_iters):     LR grows 0 → max_lr (stability)
        2. Cosine (warmup_iters -> max):   LR decays max_lr → min_lr (precision)
        3. Hold (after max_iters):         LR stays at min_lr
    
    Why: Warmup prevents early gradient explosions. Cosine decay lets the model
    take big steps early to find the right region, then tiny steps to settle
    precisely into the loss minimum.
    
    Args:
        step: Current training step (0-indexed)
        config: TrainingConfig instance with max_lr, min_lr, warmup_iters, max_iters
    
    Returns:
        Learning rate for current step
    
    Examples:
        >>> config = TrainingConfig(max_lr=6e-4, min_lr=6e-5, warmup_iters=2000, max_iters=100000)
        >>> get_learning_rate(0, config)     # First step: tiny LR
        3e-07
        >>> get_learning_rate(1000, config)  # Warmup middle
        0.0003
        >>> get_learning_rate(2000, config)  # Warmup end: max LR
        0.0006
        >>> get_learning_rate(51000, config) # Decay middle: ~half max
        0.00033
        >>> get_learning_rate(100000, config) # Decay end: min LR
        6e-05
    """
    if step < config.warmup_iters:
        # Linear warmup: 0 → max_lr
        return config.max_lr * (step + 1) / config.warmup_iters
    
    if step > config.max_iters:
        # Hold at minimum after training
        return config.min_lr
    
    # Cosine decay: max_lr → min_lr
    decay_ratio = (step - config.warmup_iters) / (config.max_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.max_lr - config.min_lr)


# ============================================================================
# Checkpointing
# ============================================================================

def save_checkpoint(model, optimizer, step: int, output_dir: str):
    """
    Saves model weights (safetensors) and optimizer state.
    
    Uses safetensors for secure, unpickled model weights and PyTorch's
    native format for optimizer state (which requires pickling).
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        step: Current training step
        output_dir: Directory to save checkpoints
    
    Example:
        >>> save_checkpoint(model, optimizer, 5000, "./snapshots")
        ✓ Checkpoint saved: ./snapshots/microgpt_step_5000.safetensors
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save model weights with safetensors (secure, cross-platform)
    weights_path = os.path.join(output_dir, f"microgpt_step_{step}.safetensors")
    raw_state_dict = model.state_dict()
    
    # Remove torch.compile() wrapper prefix if present
    clean_state_dict = {}
    for k, v in raw_state_dict.items():
        clean_name = k[10:] if k.startswith("_orig_mod.") else k
        clean_state_dict[clean_name] = v.contiguous().cpu()
    
    # Optional: Remove token embeddings to save space (re-loadable from config)
    # if "transformer.token_embedding_table.weight" in clean_state_dict:
    #     clean_state_dict.pop("transformer.token_embedding_table.weight")
    
    save_model(model, weights_path)
    
    # 2. Save optimizer state (PyTorch format)
    meta_path = os.path.join(output_dir, "latest_training_state.pt")
    torch.save({
        'step': step,
        'optimizer_state_dict': optimizer.state_dict()
    }, meta_path)
    
    print(f"✓ Checkpoint saved: {weights_path}")


def load_checkpoint(model, optimizer, checkpoint_dir: str, step: int = None):
    """
    Load a checkpoint from disk.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        checkpoint_dir: Directory containing checkpoints
        step: Specific step to load. If None, loads the latest.
    
    Returns:
        step: The step number loaded
    
    Example:
        >>> step = load_checkpoint(model, optimizer, "./snapshots", step=5000)
        Loading checkpoint from ./snapshots/microgpt_step_5000.safetensors
        ✓ Checkpoint loaded: step 5000
    """
    # Find the checkpoint to load
    if step is None:
        # Find the latest checkpoint
        import glob
        files = glob.glob(os.path.join(checkpoint_dir, "microgpt_step_*.safetensors"))
        if not files:
            print("No checkpoints found. Starting from scratch.")
            return 0
        # Extract step numbers and get the latest
        steps = [int(f.split("_step_")[1].split(".")[0]) for f in files]
        step = max(steps)
    
    # Load model weights
    weights_path = os.path.join(checkpoint_dir, f"microgpt_step_{step}.safetensors")
    if not os.path.exists(weights_path):
        print(f"Checkpoint {weights_path} not found. Starting from scratch.")
        return 0
    
    from safetensors.torch import load_file
    state_dict = load_file(weights_path)
    model.load_state_dict(state_dict, strict=False)
    print(f"✓ Model weights loaded: {weights_path}")
    
    # Load optimizer state (optional)
    meta_path = os.path.join(checkpoint_dir, "latest_training_state.pt")
    if os.path.exists(meta_path):
        meta = torch.load(meta_path, map_location="cpu")
        if 'step' in meta and meta['step'] == step:
            optimizer.load_state_dict(meta['optimizer_state_dict'])
            print(f"✓ Optimizer state loaded for step {step}")
    
    print(f"✓ Checkpoint loaded: step {step}")
    return step


# ============================================================================
# Profiling
# ============================================================================

def setup_profiler(use_cuda: bool, profile_dir: str = "./profiles"):
    """
    Creates a PyTorch profiler with hardware-appropriate settings.
    
    Args:
        use_cuda: Whether CUDA is available
        profile_dir: Directory to save profiling outputs
    
    Returns:
        Configured torch.profiler instance
    
    Example:
        >>> with setup_profiler(True) as prof:
        ...     # Your training loop here
        ...     prof.step()
    """
    os.makedirs(profile_dir, exist_ok=True)
    
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    
    if use_cuda:
        schedule = torch.profiler.schedule(
            skip_first=15,   # Skip initial warmup steps
            wait=5,          # Wait 5 steps before profiling
            warmup=2,        # Warmup for 2 steps
            active=5,        # Profile for 5 steps
            repeat=1         # Only one cycle
        )
    else:
        # CPU schedule (faster, less data)
        schedule = torch.profiler.schedule(
            skip_first=1,
            wait=1,
            warmup=1,
            active=2,
            repeat=1
        )
    
    return torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,    # Record tensor shapes
        profile_memory=True,   # Track memory usage
        with_flops=True        # Estimate FLOPs (when available)
    )


def export_profiler_results(profiler, profile_dir: str = "./profiles"):
    """
    Export profiler results to Chrome trace format and print summary.
    
    Args:
        profiler: PyTorch profiler instance
        profile_dir: Directory to save profiling outputs
    
    Returns:
        The path to the exported trace file
    """
    trace_path = os.path.join(profile_dir, "microgpt_trace.json")
    try:
        profiler.export_chrome_trace(trace_path)
        print(f"✓ Profile exported to: {trace_path}")
        
        # Print summary table
        use_cuda = torch.cuda.is_available()
        sort_key = "cuda_time_total" if use_cuda else "cpu_time_total"
        print(profiler.key_averages().table(sort_by=sort_key, row_limit=15))
        return trace_path
    except Exception as e:
        print(f"Profiler export skipped: {e}")
        return None


# ============================================================================
# Performance Metrics
# ============================================================================

def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string (e.g., "1h 23m 45s")
    
    Example:
        >>> format_time(3665)
        '1h 1m 5s'
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def calculate_throughput(tokens_per_step: int, elapsed_time: float) -> float:
    """
    Calculate tokens processed per second.
    
    Args:
        tokens_per_step: Number of tokens per optimizer step
        elapsed_time: Time elapsed in seconds
    
    Returns:
        Tokens per second
    
    Example:
        >>> calculate_throughput(131072, 2.5)
        52428.8
    """
    return tokens_per_step / elapsed_time if elapsed_time > 0 else 0