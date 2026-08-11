"""
Configuration management for MicroGPT training.
Uses dataclasses for type safety and clarity.
"""

from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class ModelConfig:
    """GPT model architecture configuration."""
    vocab_size: int = 50304
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    
    def __post_init__(self):
        """Validate configuration values."""
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.block_size > 0, "block_size must be positive"
        assert self.n_layer > 0, "n_layer must be positive"
        assert self.n_head > 0, "n_head must be positive"
        assert self.n_embd > 0, "n_embd must be positive"
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"


@dataclass
class TrainingConfig:
    """Training hyperparameters and hardware configuration."""

    # Batch settings
    micro_batch_size: int = 16
    total_batch_size: int = 128
    grad_accum_steps: int = 8  # Will be auto-calculated
    
    # Training duration
    max_iters: int = 100000
    warmup_iters: int = 2000
    
    # Learning rate
    max_lr: float = 6e-4
    min_lr: float = 6e-5  # 10% of max_lr (auto-calculated)
    
    # Optimization
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    
    # Logging & checkpointing
    snapshot_interval: int = 5000
    output_dir: str = "./snapshots"
    profile_dir: str = "./profiles"
    
    # Advanced flags
    use_tf32: bool = True  # Enable TF32 on supported GPUs
    use_amp: bool = True   # Use automatic mixed precision
    model_config: Optional[ModelConfig] = None 
    def __post_init__(self):
        """Auto-calculate derived fields and validate."""
        # Calculate gradient accumulation steps
        self.grad_accum_steps = self.total_batch_size // self.micro_batch_size
        assert self.total_batch_size % self.micro_batch_size == 0, \
            f"total_batch_size ({self.total_batch_size}) must be divisible by micro_batch_size ({self.micro_batch_size})"
        
        # Set minimum learning rate to 10% of max
        self.min_lr = self.max_lr * 0.1
        
        # Validate values
        assert self.micro_batch_size > 0, "micro_batch_size must be positive"
        assert self.total_batch_size > 0, "total_batch_size must be positive"
        assert self.grad_accum_steps > 0, "grad_accum_steps must be positive"
        assert self.max_iters > 0, "max_iters must be positive"
        assert self.warmup_iters >= 0, "warmup_iters cannot be negative"
        assert self.max_lr > 0, "max_lr must be positive"
        assert 0 < self.grad_clip_norm, "grad_clip_norm must be positive"
    
    @property
    def tokens_per_step(self) -> int:
        """Total tokens processed per optimizer step."""
        return self.total_batch_size * self.model_config.block_size


def get_configs(use_cuda: Optional[bool] = None) -> tuple[ModelConfig, TrainingConfig]:
    """
    Returns model and training configurations based on available hardware.
    
    Args:
        use_cuda: Force CUDA on/off. If None, auto-detect.
    
    Returns:
        Tuple of (ModelConfig, TrainingConfig)
    
    Examples:
        >>> model_cfg, train_cfg = get_configs()  # Auto-detect
        >>> model_cfg, train_cfg = get_configs(use_cuda=True)  # Force GPU
        >>> model_cfg, train_cfg = get_configs(use_cuda=False)  # Force CPU
    """
    if use_cuda is None:
        use_cuda = torch.cuda.is_available()
    
    if use_cuda:
        # ========== GPU Configuration (124M parameter model) ==========
        model_config = ModelConfig(
            vocab_size=50304,
            block_size=1024,
            n_layer=12,
            n_head=12,
            n_embd=768
        )
        
        training_config = TrainingConfig(
            micro_batch_size=16,
            total_batch_size=256,
            max_iters=100000,
            warmup_iters=200,
            max_lr=6e-4,
            num_workers=0,
            snapshot_interval=5000,
            output_dir="./snapshots",
            profile_dir="./profiles",
            use_tf32=True,
            use_amp=True,
            model_config=model_config,
        )
        
        # Enable TF32 for faster matrix multiplication on Ampere+ GPUs
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
    else:
        # ========== CPU Configuration (Tiny test model) ==========
        model_config = ModelConfig(
            vocab_size=50304,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=64
        )
        
        training_config = TrainingConfig(
            micro_batch_size=2,
            total_batch_size=2,
            max_iters=5,
            warmup_iters=0,
            max_lr=1e-3,
            num_workers=0,
            snapshot_interval=2,
            output_dir="./local_snapshots",
            profile_dir="./profiles",
            use_tf32=False,
            use_amp=False,
            model_config=model_config
        )
    
    return model_config, training_config


# ============================================================================
# Convenience function for quick access
# ============================================================================

def print_config_summary(model_cfg: ModelConfig, train_cfg: TrainingConfig):
    """Pretty-print configuration for user feedback."""
    print("=" * 60)
    print("MicroGPT Configuration Summary")
    print("=" * 60)
    print(f"Device:              {train_cfg.device}")
    print(f"Model:               {model_cfg.n_layer} layers, {model_cfg.n_embd} dims, {model_cfg.n_head} heads")
    print(f"Block size:          {model_cfg.block_size}")
    print(f"Vocab size:          {model_cfg.vocab_size}")
    print(f"Total params:        {model_cfg.n_layer * model_cfg.n_embd * 12 / 1e6:.1f}M (approx)")
    print("-" * 60)
    print(f"Batch size:          {train_cfg.total_batch_size} (micro: {train_cfg.micro_batch_size})")
    print(f"Grad accum steps:    {train_cfg.grad_accum_steps}")
    print(f"Max LR:              {train_cfg.max_lr:.2e}")
    print(f"Min LR:              {train_cfg.min_lr:.2e}")
    print(f"Warmup steps:        {train_cfg.warmup_iters}")
    print(f"Total steps:         {train_cfg.max_iters}")
    print(f"Checkpoint interval: {train_cfg.snapshot_interval}")
    print("=" * 60)


@dataclass
class LlamaConfig:
    vocab_size: int = 128256
    n_embd: int = 1536
    n_layer: int = 16
    n_head: int = 24
    n_kv_head: int = 8
    max_seq_len: int = 1024
 

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

@dataclass
class LocalLlamaConfig:
    vocab_size: int = 128256
    n_embd: int = 256
    n_layer: int = 2
    n_head: int = 4
    n_kv_head: int = 2
    max_seq_len: int = 256
 
