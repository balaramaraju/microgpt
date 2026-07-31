import os
import time
import torch
import torch.nn as nn
from safetensors.torch import save_file
from src.data.dataloader import build_dataloader
from src.models import MicroGPT, Config

# --- 1. DETECT EXECUTION ENVIRONMENT ---
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")

# --- 2. CONFIGURATION MATRIX (AUTO-SCALES VIA HARDWARE PLANE) ---
if USE_CUDA:
    # Production Hyperparameters for Lambda Labs GPU
    BATCH_SIZE = 8
    BLOCK_SIZE = 1024
    MAX_ITERS = 500
    SNAPSHOT_INTERVAL = 50
    OUTPUT_DIR = "./snapshots"
    
    # Large 124M parameter production architecture
    MODEL_CONFIG = Config(
        vocab_size=50304, # Padded to align with Tensor Core vector lanes
        block_size=BLOCK_SIZE,
        n_layer=12,
        n_head=12,
        n_embd=768
    )
    # Enable high-performance matrix flags across NVIDIA GPU hardware
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    # Small Toy Hyperparameters for rapid Local CPU Verification
    BATCH_SIZE = 2
    BLOCK_SIZE = 64
    MAX_ITERS = 5
    SNAPSHOT_INTERVAL = 2
    OUTPUT_DIR = "./local_snapshots"
    
    # Tiny model layout so your laptop CPU handles it instantly
    MODEL_CONFIG = Config(
        vocab_size=50304,
        block_size=BLOCK_SIZE,
        n_layer=2,
        n_head=2,
        n_embd=64
    )

LEARNING_RATE = 6e-4 if USE_CUDA else 1e-3
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Hardware Compute Target: {DEVICE}")
print(f"Model Parameters Initialized: {sum(p.numel() for p in MicroGPT(MODEL_CONFIG).parameters()):,}")

# --- 3. DATASET INGESTION ---
print("Linking streaming data from FineWeb-Edu...")
train_dataloader = build_dataloader(
    hf_path="HuggingFaceFW/fineweb-edu",
    hf_name="sample-10BT",
    split="train",
    block_size=BLOCK_SIZE,
    tokenizer_name="gpt2",
    batch_size=BATCH_SIZE
)

# --- 4. ENGINE INITIALIZATION ---
model = MicroGPT(MODEL_CONFIG).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.95))

# --- 5. SECURE SNAPSHOT EXPORT FUNCTION ---
from safetensors.torch import save_model  # <-- Change import here

def save_secure_snapshot(model, step, output_dir):
    """
    Saves the live model weights directly to disk.
    Automatically handles weight-tying / shared tensors efficiently.
    """
    snapshot_path = os.path.join(output_dir, f"microgpt_step_{step}.safetensors")
    
    # save_model takes the actual nn.Module directly, bypassing manual dictionary extraction
    save_model(model, snapshot_path)
    print(f" [SECURE EXPORT] Snapshot safely written to -> {snapshot_path}")


# --- 6. HIGH-THROUGHPUT SYSTEM OPTIMIZATION LOOP ---
model.train()
step_counter = 0
data_iter = iter(train_dataloader)
start_time = time.time()

print("Commencing system optimization pipeline...")
while step_counter < MAX_ITERS:
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(train_dataloader)
        batch = next(data_iter)
        
    # Asynchronous memory pinning transfers are only executed if target is a GPU
    inputs = batch[:, :-1].contiguous().to(DEVICE, non_blocking=USE_CUDA)
    targets = batch[:, 1:].contiguous().to(DEVICE, non_blocking=USE_CUDA)
    
    optimizer.zero_grad(set_to_none=True)
    
    # Automatically apply mixed precision if running on CUDA; fallback to float32 on CPU
    if USE_CUDA:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, loss = model(inputs, targets)
    else:
        logits, loss = model(inputs, targets)
        
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    step_counter += 1
    
    # Log progress at every step locally, or every 10 steps on cloud instances
    if not USE_CUDA or step_counter % 10 == 0:
        elapsed = time.time() - start_time
        print(f"Step {step_counter}/{MAX_ITERS} | Loss: {loss.item():.4f} | Performance Time: {elapsed:.2f}s")
        start_time = time.time()
        
    if step_counter % SNAPSHOT_INTERVAL == 0:
        save_secure_snapshot(model, step_counter, OUTPUT_DIR)

# Write final state dictionary payload
save_secure_snapshot(model, "final", OUTPUT_DIR)
print("Training execution engine shutdown cleanly.")
