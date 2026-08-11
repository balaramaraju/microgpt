"""
Inference script for MicroGPT model.
Loads a trained checkpoint and generates text from a prompt.
"""

import os
import torch
import torch.nn.functional as F
import tiktoken
from safetensors.torch import load_file
from src import MicroGPT
from src.config import ModelConfig as GPTConfig

# -----------------------------------------------------------------------------
# Device configuration
# -----------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active Inference Execution Plane: {DEVICE.type.upper()}")

# -----------------------------------------------------------------------------
# Model configuration
# -----------------------------------------------------------------------------
MODEL_CONFIG = GPTConfig(
    vocab_size=50304,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_embd=768
)

model = MicroGPT(MODEL_CONFIG).to(DEVICE)

# -----------------------------------------------------------------------------
# Load checkpoint
# -----------------------------------------------------------------------------
SNAPSHOT_PATH = "C:\\Users\\balar\\code\\snapshots\\microgpt_step_20000.safetensors"

if os.path.exists(SNAPSHOT_PATH):
    # Load the raw state dict
    state_dict = load_file(SNAPSHOT_PATH, device=str(DEVICE))
    
    # Remove the _orig_mod. prefix from all keys (added by torch.compile)
    clean_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            clean_key = key[10:]  # Remove "_orig_mod." prefix
        else:
            clean_key = key
        clean_state_dict[clean_key] = value
    
    # Load the cleaned state dict
    model.load_state_dict(clean_state_dict, strict=False)
    print(f" [SUCCESS] Loaded checkpoint: {SNAPSHOT_PATH}")
else:
    print(f" [WARNING] Checkpoint not found: {SNAPSHOT_PATH}")
    print(" [INFO] Running with randomly initialized weights.")

# Tie input and output embeddings (weight sharing)
if hasattr(model, "tie_weights"):
    model.tie_weights()

# Match training dtype: cast model to bf16 (CUDA) so inference doesn't perform
# on-the-fly fp32->bf16 casts (_to_copy kernels) inside the autocast region.
if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported():
    model = model.to(dtype=torch.bfloat16)

model.eval()

# -----------------------------------------------------------------------------
# Verify model
# -----------------------------------------------------------------------------
print(f"Model parameter count: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

test_input = torch.randint(0, 50304, (1, 10), device=DEVICE)
with torch.no_grad():
    logits, _ = model(test_input)
    print(f"Logits shape: {logits.shape}")

# -----------------------------------------------------------------------------
# Inference settings
# -----------------------------------------------------------------------------
if DEVICE.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    inference_dtype = torch.bfloat16
    use_amp = True
else:
    inference_dtype = torch.float32
    use_amp = False

tokenizer = tiktoken.get_encoding("gpt2")

# -----------------------------------------------------------------------------
# Generate text
# -----------------------------------------------------------------------------

for prompt_text in [
    # Abstract / Philosophical
    "The universe is silent because",
    "If time were a river, then",
    "The opposite of love is not hate, but",
    "We are made of stardust, which means",
    "The most beautiful thing about being human is",
    # Creative / Narrative
    "The last library on Earth held a secret:",
    "She opened the door and found a world where",
    "The clock struck thirteen, and suddenly",
    "Deep beneath the ocean, a light flickered from",
    "The stranger at the tavern spoke only in riddles:",
    # Speculative / Sci-Fi
    "A century after humans vanished, the cities",
    "The alien ambassador's first words to humanity were",
    "They said the machine could predict death. I asked it",
    "In the simulation, I lived a thousand lives before",
    "The signal from deep space was not random — it was",
]:
    print(f"\nPrompt: {prompt_text}")

    input_ids = tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"})
    x = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

    TEMPERATURE = 0.7
    TOP_K = 40
    TOKENS_TO_GENERATE = 100
    REPETITION_PENALTY = 1.2  # >1.0 penalizes repetition

    print("Output: ", end="", flush=True)

    # Track generated tokens to apply repetition penalty
    generated_tokens = []

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=inference_dtype, enabled=use_amp):
            for _ in range(TOKENS_TO_GENERATE):
                # Crop to block size if needed
                x_cond = x if x.size(1) <= MODEL_CONFIG.block_size else x[:, -MODEL_CONFIG.block_size:]

                if DEVICE.type == "cpu":
                    x_cond = x_cond.contiguous()

                # Forward pass
                logits, _ = model(x_cond)
                next_token_logits = logits[:, -1, :] / TEMPERATURE

                # Apply repetition penalty
                if REPETITION_PENALTY != 1.0:
                    for token in set(generated_tokens):
                        next_token_logits[:, token] /= REPETITION_PENALTY

                # Top-k filtering
                if TOP_K > 0:
                    v, _ = torch.topk(next_token_logits, min(TOP_K, next_token_logits.size(-1)))
                    next_token_logits[next_token_logits < v[:, [-1]]] = -float('Inf')

                # Sample from the filtered distribution
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Append and decode
                generated_tokens.append(next_token.item())
                x = torch.cat((x, next_token), dim=1)
                print(tokenizer.decode([next_token.item()]), end="", flush=True)


print("\n\nInference engine pipeline exited cleanly.")