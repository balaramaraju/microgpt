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

def run_inference(model, tokenizer, prompt: str, max_tokens: int = 50,
                  device: str = "cpu", temperature: float = 1.0):
    """
    Generate text from a prompt for qualitative evaluation using tiktoken.

    Args:
        model: PyTorch model
        tokenizer: tiktoken encoding (e.g. tiktoken.get_encoding("gpt2"))
        prompt: Input text to continue from
        max_tokens: Maximum number of new tokens to generate
        device: Device to run inference on
        temperature: Sampling temperature (higher = more random)

    Returns:
        Generated text string

    Example:
        >>> text = run_inference(model, tokenizer, "The future of AI is")
        The future of AI is a transformative force that will reshape...
    """
    model.eval()

    try:
        block_size = model.config.block_size
    except AttributeError:
        block_size = 1024

    input_ids = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated_ids = []

    with torch.no_grad():
        for _ in range(max_tokens):
            x_cond = x if x.size(1) <= block_size else x[:, -block_size:]

            if device == "cpu":
                x_cond = x_cond.contiguous()

            logits, _ = model(x_cond)
            next_token_logits = logits[:, -1, :] / temperature

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            x = torch.cat((x, next_token), dim=1)
            generated_ids.append(next_token.item())

    generated_text = tokenizer.decode(generated_ids)
    model.train()
    return generated_text


def log_metrics(step: int, loss: float, lr: float, throughput: float, 
                elapsed: float, log_file: str = "training_log.csv",
                dataset_tokens: dict = None):
    """
    Append training metrics to CSV file.
    
    Args:
        step: Current training step
        loss: Current loss value
        lr: Current learning rate
        throughput: Tokens per second
        elapsed: Time elapsed since last log
        log_file: Path to CSV file
        dataset_tokens: Optional dict mapping dataset name -> tokens downloaded
    
    Example:
        >>> log_metrics(100, 5.42, 0.0006, 52428.8, 2.5)
        Appends: 100,5.4200,0.000600,52428.8,2.50
        >>> log_metrics(100, 5.42, 0.0006, 52428.8, 2.5, dataset_tokens={"fineweb-edu": 1000})
        Appends: 100,5.4200,0.000600,52428.8,2.50,1000
    """
    import csv
    
    dataset_tokens = dataset_tokens or {}
    base_headers = ["step", "loss", "lr", "throughput", "elapsed_seconds"]
    token_headers = [f"tokens_{name}" for name in dataset_tokens.keys()]
    headers = base_headers + token_headers
    row = [step, f"{loss:.4f}", f"{lr:.6f}", f"{throughput:.1f}", f"{elapsed:.2f}"]
    row += [dataset_tokens.get(name, 0) for name in dataset_tokens.keys()]
    
    file_exists = os.path.isfile(log_file)
    if not file_exists:
        with open(log_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerow(row)
        return
    
    # File exists: check the existing header
    with open(log_file, mode='r', newline='') as rf:
        reader = csv.reader(rf)
        try:
            existing_header = next(reader)
        except StopIteration:
            existing_header = []
    
    if existing_header == headers:
        # Header matches: append the row
        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
    else:
        # Header mismatch (e.g. from a previous run without dataset columns):
        # rewrite the file with the new header (drop old data to avoid mismatch)
        with open(log_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerow(row)


def save_checkpoint(model, optimizer, step: int, output_dir: str, 
                    tokenizer=None, prompt="The future of AI is"):
    """
    Saves model weights (safetensors) and optimizer state.
    
    Uses safetensors for secure, unpickled model weights and PyTorch's
    native format for optimizer state (which requires pickling).
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        step: Current training step
        output_dir: Directory to save checkpoints
        tokenizer: Optional tokenizer for inference samples
        prompt: Prompt for inference sample
    
    Example:
        >>> save_checkpoint(model, optimizer, 5000, "./snapshots")
        ✓ Checkpoint saved: ./snapshots/microgpt_step_5000.safetensors
        ✓ Sample saved: ./snapshots/samples_step_5000.txt
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save model weights with safetensors (handles shared tensors)
    weights_path = os.path.join(output_dir, f"microgpt_step_{step}.safetensors")
    save_model(model, weights_path)
    print(f"✓ Checkpoint saved: {weights_path}")
    
    # 2. Save optimizer state (PyTorch format)
    meta_path = os.path.join(output_dir, "latest_training_state.pt")
    torch.save({
        'step': step,
        'optimizer_state_dict': optimizer.state_dict()
    }, meta_path)
    
    # 3. Save inference sample (every 1000 steps)
    if tokenizer is not None and step % 1000 == 0:
        device = next(model.parameters()).device
        sample = run_inference(model, tokenizer, prompt, device=device)
        sample_path = os.path.join(output_dir, f"samples_step_{step}.txt")
        with open(sample_path, 'w') as f:
            f.write(f"Step {step}\n")
            f.write(f"Prompt: {prompt}\n")
            f.write(f"Generated: {sample}\n")
        print(f"✓ Sample saved: {sample_path}")


def load_checkpoint(model, optimizer, checkpoint_path: str, step: int = None):
    """
    Load a checkpoint from disk.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        checkpoint_path: Path to a specific .safetensors checkpoint file,
            OR a directory containing checkpoints. If a directory is given
            and step is None, loads the latest checkpoint in that directory.
        step: Specific step to load (only used when checkpoint_path is a directory).
    
    Returns:
        step: The step number loaded
    
    Examples:
        >>> step = load_checkpoint(model, optimizer, "./snapshots/microgpt_step_5000.safetensors")
        ✓ Checkpoint loaded: step 5000

        >>> step = load_checkpoint(model, optimizer, "./snapshots", step=5000)
        Loading checkpoint from ./snapshots/microgpt_step_5000.safetensors
        ✓ Checkpoint loaded: step 5000
    """
    # Determine if input is a file or directory
    if os.path.isfile(checkpoint_path):
        # Direct file path given
        weights_path = checkpoint_path
        checkpoint_dir = os.path.dirname(checkpoint_path)
        # Extract step from filename (e.g. microgpt_step_5000.safetensors -> 5000)
        fname = os.path.basename(weights_path)
        if "_step_" in fname:
            step = int(fname.split("_step_")[1].split(".")[0])
        else:
            print(f"Could not parse step from filename: {fname}")
            return 0
    else:
        # Directory given
        checkpoint_dir = checkpoint_path
        if step is None:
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
    
    load_model(model, weights_path)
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