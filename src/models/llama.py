import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        return norm_x.to(orig_dtype) * self.weight

class SwiGLUMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = self.get_hidden_dim(config.n_embd)
        self.w1 = nn.Linear(config.n_embd, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(self.hidden_dim, config.n_embd, bias=False)
        self.w3 = nn.Linear(config.n_embd, self.hidden_dim, bias=False)

    @staticmethod
    def get_hidden_dim(n_embd: int) -> int:
        hidden_dim = int(2 * (n_embd * 4) / 3)
        hidden_dim = ((hidden_dim + 255) // 256) * 256
        return hidden_dim

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)

class SimpleRoPE(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 500000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        position = torch.arange(max_seq_len).float()
        sinusoid_inp = torch.outer(position, inv_freq)
        sinusoid_inp = torch.cat((sinusoid_inp, sinusoid_inp), dim=-1)
        self.register_buffer("cos_cached", sinusoid_inp.cos()[None, :, None, :])
        self.register_buffer("sin_cached", sinusoid_inp.sin()[None, :, None, :])

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cached[:, :seq_len, :, :]
        sin = self.sin_cached[:, :seq_len, :, :]
        return (x * cos) + (rotate_half(x) * sin)

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bs, n_kv_head, seqlen, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_head, n_rep, seqlen, head_dim)
        .reshape(bs, n_kv_head * n_rep, seqlen, head_dim)
    )

class LlamaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.num_queries_per_kv = self.n_head // self.n_kv_head

        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.rope = SimpleRoPE(head_dim=self.head_dim, max_seq_len=config.max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim)

        q = self.rope(q, seq_len=T)
        k = self.rope(k, seq_len=T)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        k = repeat_kv(k, self.num_queries_per_kv)
        v = repeat_kv(v, self.num_queries_per_kv)

        out = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=None, 
            dropout_p=0.0, 
            is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)

class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(dim=config.n_embd)
        self.attention = LlamaAttention(config)
        self.ffn_norm = RMSNorm(dim=config.n_embd)
        self.feed_forward = SwiGLUMLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x

class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.layers = nn.ModuleList([LlamaBlock(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(dim=config.n_embd)
        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, targets: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _bsz, seqlen = tokens.shape
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.output(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                targets.view(-1), 
                ignore_index=-1
            )
        return logits, loss
