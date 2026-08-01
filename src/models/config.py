
from dataclasses import dataclass

@dataclass
class Config:
    """Hardware-aligned configuration matching a 124M parameter footprint."""
    block_size: int = 1024     # Maximum sequence length context window
    vocab_size: int = 50304     # Padded to a multiple of 64/128 for Tensor Core efficiency
    n_layer: int = 12          # Number of transformer blocks
    n_head: int = 12           # Number of attention heads
    n_embd: int = 768          # Embedding dimension/hidden channel size
    dropout: float = 0.0       # Dropout rate for regularized training