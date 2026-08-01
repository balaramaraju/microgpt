import os
import time
import math
import torch
import torch.nn as nn
import torch.profiler
from safetensors.torch import save_file, load_file
from src import MicroGPT, Config, build_dataloader

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")

if USE_CUDA:
    MICRO_BATCH_SIZE = 16
    NUM_WORKERS = 4
    BLOCK_SIZE = 1024
    TOTAL_BATCH_SIZE = 128  
    GRAD_ACCUM_STEPS = TOTAL_BATCH_SIZE // MICRO_BATCH_SIZE
    MAX_ITERS = 100000          
    WARMUP_ITERS = 2000         
    SNAPSHOT_INTERVAL = 5000   
    OUTPUT_DIR = "./snapshots"
    PROFILE_DIR = "./profiles"
    
    MODEL_CONFIG = Config(
        vocab_size=50304,
        block_size=BLOCK_SIZE,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.1
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    MICRO_BATCH_SIZE = 2
    NUM_WORKERS = 0
    BLOCK_SIZE = 64
    GRAD_ACCUM_STEPS = 1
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
        n_embd=64,
        dropout=0.0
    )

MAX_LR = 6e-4 if USE_CUDA else 1e-3
MIN_LR = MAX_LR * 0.1         
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROFILE_DIR, exist_ok=True)

print(f"Hardware Compute Target: {DEVICE}")

def get_learning_rate(it):
    """Calculates step learning rates using a cosine decay schedule with warmup."""
    if it < WARMUP_ITERS:
        return MAX_LR * (it + 1) / WARMUP_ITERS
    if it > MAX_ITERS:
        return MIN_LR
    decay_ratio = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)

def save_secure_snapshot(model, optimizer, step, output_dir):
    """Saves a clean, compiler-agnostic state dictionary to disk via safetensors."""
    snapshot_path = os.path.join(output_dir, f"microgpt_step_{step}.safetensors")
    raw_state_dict = model.state_dict()
    clean_state_dict = {}
    for k, v in raw_state_dict.items():
        clean_name = k[10:] if k.startswith("_orig_mod.") else k
        clean_state_dict[clean_name] = v.contiguous().cpu()
        
    if "transformer.token_embedding_table.weight" in clean_state_dict:
        clean_state_dict.pop("transformer.token_embedding_table.weight")
        
    save_file(clean_state_dict, snapshot_path)
    state_meta_path = os.path.join(output_dir, "latest_training_state.pt")
    torch.save({'step': step, 'optimizer_state_dict': optimizer.state_dict()}, state_meta_path)
    print(f" [PRO] Clean weight snapshot written to disk -> {snapshot_path}")

print("Linking streaming data from FineWeb-Edu...")
train_dataloader = build_dataloader(
    hf_path="HuggingFaceFW/fineweb-edu",
    hf_name="sample-10BT",
    split="train",
    block_size=BLOCK_SIZE,
    tokenizer_name="gpt2",
    batch_size=MICRO_BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=(NUM_WORKERS > 0)
)

model = MicroGPT(MODEL_CONFIG).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01, betas=(0.9, 0.95))

start_step = 0
checkpoint_path = os.path.join(OUTPUT_DIR, "latest_training_state.pt")

if os.path.exists(checkpoint_path):
    print(f" Found existing training state snapshot: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    start_step = checkpoint['step']
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    weights_path = os.path.join(OUTPUT_DIR, f"microgpt_step_{start_step}.safetensors")
    if os.path.exists(weights_path):
        state_dict = load_file(weights_path, device=str(DEVICE))
        model.load_state_dict(state_dict, strict=False)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        print(f" [SUCCESS] Fully restored training step state from iteration step: {start_step}")
    else:
        print(f" [ERROR] Structural weights file missing at {weights_path}. Starting clean run from 11k base.")
        start_step = 0
else:
    # Explicit fallback to manual raw path check for your current 11,000 snapshot
    fallback_11k = r"C:\Users\balar\code\mygptcode-profiles\microgpt_step_11000.safetensors" if not USE_CUDA else "./snapshots/microgpt_step_11000.safetensors"
    if os.path.exists(fallback_11k):
        state_dict = load_file(fallback_11k, device=str(DEVICE))
        model.load_state_dict(state_dict, strict=False)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        start_step = 11000
        print(f" [SUCCESS] Warm-started model layers with your custom step 11000 checkpoint weights.")

if USE_CUDA and hasattr(torch, "compile"):
    print("Compiling model graph with torch.compile...")
    model = torch.compile(model)

activities = [torch.profiler.ProfilerActivity.CPU]
if USE_CUDA:
    activities.append(torch.profiler.ProfilerActivity.CUDA)

prof_schedule = torch.profiler.schedule(skip_first=15, wait=5, warmup=2, active=5, repeat=1) if USE_CUDA else torch.profiler.schedule(skip_first=1, wait=1, warmup=1, active=2, repeat=1)

model.train()
step_counter = start_step  
data_iter = iter(train_dataloader)
tokens_per_global_step = TOTAL_BATCH_SIZE * BLOCK_SIZE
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
        optimizer.zero_grad(set_to_none=True)
        loss_accumulator = 0.0
        
        for micro_step in range(GRAD_ACCUM_STEPS):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dataloader)
                batch = next(data_iter)
                
            lr = get_learning_rate(step_counter)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
                
            inputs = batch[:, :-1].contiguous().to(DEVICE, non_blocking=USE_CUDA)
            targets = batch[:, 1:].contiguous().to(DEVICE, non_blocking=USE_CUDA)
            
            if USE_CUDA:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, loss = model(inputs, targets)
                    loss = loss / GRAD_ACCUM_STEPS
            else:
                logits, loss = model(inputs, targets)
                loss = loss / GRAD_ACCUM_STEPS
                
            loss_accumulator += loss.item()
            loss.backward()
            
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        prof.step()
        step_counter += 1
        
        actual_loss = loss_accumulator * GRAD_ACCUM_STEPS
        if not USE_CUDA or step_counter % 10 == 0:
            elapsed = time.time() - start_time
            tokens_per_sec = tokens_per_global_step / elapsed if elapsed > 0 else 0
            print(f"Step {step_counter}/{MAX_ITERS} | Loss: {actual_loss:.4f} | LR: {lr:.6f} | Time: {elapsed:.4f}s | Throughput: {tokens_per_sec:.1f} tok/s")
            start_time = time.time()
            
        if step_counter % SNAPSHOT_INTERVAL == 0:
            save_secure_snapshot(model, optimizer, step_counter, OUTPUT_DIR)

try:
    prof.export_chrome_trace(trace_path)
    print(f"\n[PROFILER] Chrome trace exported to -> {trace_path}")
    sort_key = "cuda_time_total" if USE_CUDA else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_key, row_limit=15))
except Exception as e:
    print(f"Profiler visual log output bypassed: {e}")

save_secure_snapshot(model, optimizer, step_counter, OUTPUT_DIR)
print("Training execution engine shutdown cleanly.")
