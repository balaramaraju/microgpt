# gpt.py
import torch
import torch.nn as nn
from torch.nn import functional as F
from .config import Config as GPTConfig

class SelfAttention(nn.Module):
    """Stateless multi-head self-attention with causal masking.
    
    Uses standard PyTorch Flash Attention (SDPA) for hardware acceleration.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embed = config.n_embd
        
        # Infrastructure Optimization: Disable bias arrays to save memory bandwidth
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size() # Batch size, sequence length, embedding channels
        
        # Calculate query, key, values for all heads in a single fused linear step
        qkv = self.c_attn(x)
        q, k, v = torch.split(qkv, self.n_embed, dim=2)
        
        # Reshape to (B, n_head, T, head_dim) to support parallel matrix operations
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        # System Optimization: Drop explicit manual masking matrices.
        # F.scaled_dot_product_attention natively triggers optimal hardware FlashAttention kernels.
        dropout_val = 0.1 if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_val, is_causal=True)
        
        # Re-assemble head dimensions contiguously back into the original channel shape (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network block using GeLU."""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Block(nn.Module):
    """Transformer block enforcing modern Pre-LayerNormalization topology."""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = SelfAttention(config)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class MicroGPT(nn.Module):
    """Complete stateless 124M core GPT-style language model."""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd),
            position_embedding_table = nn.Embedding(config.block_size, config.n_embd),
            blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ly_n = nn.LayerNorm(config.n_embd)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Optimization: Weight-tying
        self.transformer.token_embedding_table.weight = self.lm_head.weight
        
        # Initialize weights safely before training or distributed launching
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Standard parametric initialization following industry GPT baselines."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_tokens: torch.Tensor, target_tokens: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = input_tokens.size()
        assert T <= self.config.block_size, f"Context length {T} exceeds structural max window {self.config.block_size}"
        
        token_embeds = self.transformer.token_embedding_table(input_tokens)
        pos_indices = torch.arange(0, T, dtype=torch.long, device=input_tokens.device)
        position_embeddings = self.transformer.position_embedding_table(pos_indices)
        
        x = token_embeds + position_embeddings
        
        for block in self.transformer.blocks:
            x = block(x)
            
        x = self.transformer.ly_n(x)
        logits = self.lm_head(x)
        
        loss = None
        if target_tokens is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            target_tokens = target_tokens.view(B * T)
            loss = F.cross_entropy(logits, target_tokens)
            
        return logits, loss
