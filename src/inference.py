import os
import torch
import torch.nn.functional as F
import tiktoken
from safetensors.torch import load_file
from src import MicroGPT, Config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_CONFIG = Config(
    vocab_size=50304,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_embd=768,
    dropout=0.0
)

if DEVICE.type == "cuda":
    SNAPSHOT_PATH = "./snapshots/microgpt_step_final.safetensors"
else:
    SNAPSHOT_PATH = r"C:\Users\balar\code\mygptcode-profiles\microgpt_step_25000.safetensors"

print(f"Active Inference Execution Plane: {DEVICE.type.upper()}")

model = MicroGPT(MODEL_CONFIG).to(DEVICE)

if os.path.exists(SNAPSHOT_PATH):
    state_dict = load_file(SNAPSHOT_PATH, device=str(DEVICE))
    model.load_state_dict(state_dict, strict=False)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    print(f" [SUCCESS] Secure compiled safetensors parameters normalized and loaded from: {SNAPSHOT_PATH}")
else:
    print(f" [LAUNCH WARNING] Snapshot asset not spotted at {SNAPSHOT_PATH}. Running on raw weights.")

if hasattr(model, "tie_weights"):
    model.tie_weights()
model.eval()

if DEVICE.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    inference_dtype = torch.bfloat16
    use_amp = True
else:
    inference_dtype = torch.float32
    use_amp = False

tokenizer = tiktoken.get_encoding("gpt2")
prompt_text = "The sky is blue but ocean and "
print(f"\nPrompt: {prompt_text}")

input_ids = tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"})
x = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

TEMPERATURE = 0.7        
TOP_K = 50               
TOKENS_TO_GENERATE = 40

print("Output: ", end="", flush=True)

with torch.no_grad():
    with torch.amp.autocast(device_type="cuda", dtype=inference_dtype, enabled=use_amp):
        for _ in range(TOKENS_TO_GENERATE):
            x_cond = x if x.size(1) <= MODEL_CONFIG.block_size else x[:, -MODEL_CONFIG.block_size:]
            
            if DEVICE.type == "cpu":
                x_cond = x_cond.contiguous()
                
            logits, _ = model(x_cond)
            next_token_logits = logits[:, -1, :] / TEMPERATURE
            
            v, _ = torch.topk(next_token_logits, min(TOP_K, next_token_logits.size(-1)))
            next_token_logits[next_token_logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            x = torch.cat((x, next_token), dim=1)
            print(tokenizer.decode([next_token.item()]), end="", flush=True)

print("\n\nInference engine pipeline exited cleanly.")
