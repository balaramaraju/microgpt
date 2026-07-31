import os
import time
import math
import torch
import torch.nn as nn
import torch.profiler
from safetensors.torch import save_model
from src.models import MicroGPT, Config
from src.data.dataloader import build_dataloader

# --- 1. DETECT EXECUTION ENVIRONMENT ---
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")

# --- 2. CONFIGURATION MATRIX ---
if USE_CUDA:
    BATCH_SIZE = 16            # Scaled up for Ampere Tensor Core saturation
    NUM_WORKERS = 4            # Background CPU workers for asynchronous data loading
    BLOCK_SIZE = 1024
    MAX_ITERS = 25000          # Scaled up to 25,000 for deep convergence
    WARMUP_ITERS = 500         # Gradual optimizer warmup steps
    SNAPSHOT_INTERVAL = 1000   # Capture a secure snapshot every 1,000 iterations
    OUTPUT_DIR = "./snapshots"
    PROFILE_DIR = "./profiles"
    
    MODEL_CONFIG = Config(
        vocab_size=50304,
        block_size=BLOCK_SIZE,
        n_layer=12,
        n_head=12,
        n_embd=768
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    BATCH_SIZE = 2
    NUM_WORKERS = 0
    BLOCK_SIZE = 64
    MAX_ITERS = 5
    WARMUP_ITERS = 0
    SNAPSHOT_INTERVAL = 2
    OUTPUT_DIR = "./local_snapshots"
    PROFILE_DIR = "./profiles"
    
    MODEL_CONFIG = Config(
        vocab_size=50304,
        block_size=BLOCK_SIZE,
        n_layer=2,
        n_head=2,
        n_embd=64
    )

MAX_LR = 6e-4 if USE_CUDA else 1e-3
MIN_LR = MAX_LR * 0.1         # Cool down to 10% of maximum learning rate
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROFILE_DIR, exist_ok=True)

print(f"Hardware Compute Target: {DEVICE}")

# --- 3. DYNAMIC COSINE LEARNING RATE CALCULATOR ---
def get_learning_rate(it):
    """Calculates step learning rates using a cosine decay schedule with warmup."""
    if it < WARMUP_ITERS:
        return MAX_LR * (it + 1) / WARMUP_ITERS
    if it > MAX_ITERS:
        return MIN_LR
    decay_ratio = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)

# --- 4. DATASET INGESTION ---
print("Linking streaming data from FineWeb-Edu...")
train_dataloader = build_dataloader(
    hf_path="HuggingFaceFW/fineweb-edu",
    hf_name="sample-10BT",
    split="train",
    block_size=BLOCK_SIZE,
    tokenizer_name="gpt2",
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=(NUM_WORKERS > 0)
)

# --- 5. ENGINE INITIALIZATION ---
model = MicroGPT(MODEL_CONFIG).to(DEVICE)
if USE_CUDA and hasattr(torch, "compile"):
    try:
        print("Compiling model graph with torch.compile for kernel fusion and CUDA Graph optimization...")
        model = torch.compile(model)
    except Exception as e:
        print(f"torch.compile skipped: {e}")

optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01, betas=(0.9, 0.95))

def save_secure_snapshot(model, step, output_dir):
    """Saves weight states using safe, unpickled safetensors format."""
    snapshot_path = os.path.join(output_dir, f"microgpt_step_{step}.safetensors")
    save_model(model, snapshot_path)
    print(f" [SECURE EXPORT] Snapshot safely written to -> {snapshot_path}")

# --- 6. PROFILER CONFIGURATION ---
activities = [torch.profiler.ProfilerActivity.CPU]
if USE_CUDA:
    activities.append(torch.profiler.ProfilerActivity.CUDA)
    # GPU schedule: Skip initial 10 startup steps, wait 5 steps, warmup 2 steps, capture 5 active steps
    prof_schedule = torch.profiler.schedule(skip_first=10, wait=5, warmup=2, active=5, repeat=1)
else:
    # CPU fallback schedule for quick local test runs
    prof_schedule = torch.profiler.schedule(skip_first=1, wait=1, warmup=1, active=2, repeat=1)

# --- 7. HIGH-THROUGHPUT SYSTEM OPTIMIZATION LOOP ---
model.train()
step_counter = 0
data_iter = iter(train_dataloader)
tokens_per_batch = BATCH_SIZE * BLOCK_SIZE
start_time = time.time()

print("Commencing system optimization pipeline with profiling...")

trace_path = os.path.join(PROFILE_DIR, "microgpt_trace.json")

with torch.profiler.profile(
    activities=activities,
    schedule=prof_schedule,
    record_shapes=True,
    profile_memory=True,
    with_flops=True
) as prof:

    while step_counter < MAX_ITERS:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            batch = next(data_iter)
            
        # Dynamically inject the decaying step learning rate directly into the optimizer
        lr = get_learning_rate(step_counter)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            
        inputs = batch[:, :-1].contiguous().to(DEVICE, non_blocking=USE_CUDA)
        targets = batch[:, 1:].contiguous().to(DEVICE, non_blocking=USE_CUDA)
        
        optimizer.zero_grad(set_to_none=True)
        
        if USE_CUDA:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, loss = model(inputs, targets)
        else:
            logits, loss = model(inputs, targets)
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        prof.step()
        step_counter += 1
        
        if not USE_CUDA or step_counter % 10 == 0:
            elapsed = time.time() - start_time
            tokens_per_sec = tokens_per_batch / elapsed if elapsed > 0 else 0
            print(f"Step {step_counter}/{MAX_ITERS} | Loss: {loss.item():.4f} | LR: {lr:.6f} | Time: {elapsed:.4f}s | Throughput: {tokens_per_sec:.1f} tok/s")
            start_time = time.time()
            
        if step_counter % SNAPSHOT_INTERVAL == 0:
            save_secure_snapshot(model, step_counter, OUTPUT_DIR)

# Export Chrome trace for visualization
prof.export_chrome_trace(trace_path)
print(f"\n[PROFILER] Chrome trace exported to -> {trace_path}")

print("\n" + "="*80)
print("TOP 15 PROFILER KERNEL EXECUTION BREAKDOWN")
print("="*80)
sort_key = "cuda_time_total" if USE_CUDA else "cpu_time_total"
print(prof.key_averages().table(sort_by=sort_key, row_limit=15))
print("="*80 + "\n")

save_secure_snapshot(model, "final", OUTPUT_DIR)
print("Training execution engine shutdown cleanly.")

