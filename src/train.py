"""
MicroGPT Training Script
"""

import os
import json
import time
import argparse
import torch
import tiktoken
from src.config import get_configs, print_config_summary
from src.utils import (
    get_learning_rate, 
    save_checkpoint, 
    load_checkpoint,
    setup_profiler,
    run_inference,     
    log_metrics,        
    export_profiler_results,
    format_time,
    calculate_throughput
)
from src.models.gpt import MicroGPT
from src.data.dataloader import build_multi_dataloader, DownloadStats


def train(preload_dir: str = None):
    # ---------- 1. Setup ----------
    model_config, train_config = get_configs()
    print_config_summary(model_config, train_config)
    
    # Create directories
    os.makedirs(train_config.output_dir, exist_ok=True)
    os.makedirs(train_config.profile_dir, exist_ok=True)
    
    # Enable high-precision matmul so FP32 ops dispatch to TF32/BF16 Tensor Cores
    if train_config.device == "cuda":
        torch.set_float32_matmul_precision("high")
    
    # ---------- 2. Data ----------
    # Load dataset configuration from training_config.json
    config_path = "training_config.json"
    datasets = None
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            file_config = json.load(f)
        datasets = file_config.get("datasets")
        if datasets:
            print(f"Loading {len(datasets)} datasets from {config_path}:")
            for ds in datasets:
                name = ds.get("hf_name") or "default"
                print(f"  - {ds['hf_path']} ({name})")
    
    print("\nLoading data...")
    download_stats = DownloadStats()
    if datasets:
        train_loader = build_multi_dataloader(
            datasets=datasets,
            block_size=model_config.block_size,
            tokenizer_name="gpt2",
            batch_size=train_config.micro_batch_size,
            num_workers=0,  
            pin_memory=(train_config.device == "cuda"),
            persistent_workers=False,
            stats=download_stats
        )
    else:
        # Fallback to default single dataset
        from src.data.dataloader import build_dataloader
        train_loader = build_dataloader(
            hf_path="HuggingFaceFW/fineweb-edu",
            hf_name="sample-10BT",
            split="train",
            block_size=model_config.block_size,
            tokenizer_name="gpt2",
            batch_size=train_config.micro_batch_size,
            num_workers=0,  
            pin_memory=(train_config.device == "cuda"),
            persistent_workers=False,
            stats=download_stats
        )
    
    # ---------- 2.5. Tokenizer ----------
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # ---------- 3. Model ----------
    # Initialize model directly in bf16 (CUDA) to avoid on-the-fly fp32->bf16
    # casts (triton_per_fused__to_copy kernels) during every autocast forward.
    model_dtype = (
        torch.bfloat16
        if train_config.device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = MicroGPT(model_config).to(device=train_config.device, dtype=model_dtype)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.max_lr,
        weight_decay=train_config.weight_decay,
        betas=(train_config.beta1, train_config.beta2)
    )
    
    # ---------- 3.5. Resume from checkpoint (optional) ----------
    step = 0
    if preload_dir:
        print(f"\nLoading checkpoint from: {preload_dir}")
        step = load_checkpoint(model, optimizer, preload_dir)
        if step > 0:
            print(f"✓ Resuming training from step {step}")
        else:
            print("No valid checkpoint found. Starting from scratch.")
    
    # Optional: torch.compile for speed (after loading weights)
    if train_config.device == "cuda" and hasattr(torch, "compile"):
        print("Compiling with torch.compile (max-autotune)...")
        model = torch.compile(model, mode="max-autotune")
    
    # ---------- 4. Training Loop ----------
    model.train()
    data_iter = iter(train_loader)
    start_time = time.time()
    
    print(f"\nTraining for {train_config.max_iters} steps (starting at step {step})...\n")
    
    profiler = setup_profiler(
        use_cuda=(train_config.device == "cuda"),
        profile_dir=train_config.profile_dir
    )
    
    with profiler:
        while step < train_config.max_iters:
            optimizer.zero_grad(set_to_none=True)
            loss_accum = torch.zeros((), device=train_config.device)
            
            # ---------- Gradient Accumulation ----------
            for micro_step in range(train_config.grad_accum_steps):
                # Mark CUDA Graph step boundary so max-autotune's static memory
                # buffers are safely reused across micro-batches (prevents
                # overwriting tensors from prior graph invocations).
                if train_config.device == "cuda" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                
                # Get batch
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)
                
                # Update learning rate (once per global step)
                lr = get_learning_rate(step, train_config)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                
                # Move to device
                inputs = batch[:, :-1].contiguous().to(train_config.device)
                targets = batch[:, 1:].contiguous().to(train_config.device)
                
                # Forward + backward with optional mixed precision
                if train_config.use_amp and train_config.device == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, loss = model(inputs, targets)
                        loss = loss / train_config.grad_accum_steps
                else:
                    _, loss = model(inputs, targets)
                    loss = loss / train_config.grad_accum_steps
                
                # Clone to escape the CUDA Graph static output buffer before
                # accumulating across micro-steps (without this, subsequent
                # graph runs overwrite the detached tensor's memory).
                loss_accum += loss.detach().clone()
                loss.backward()
            
            # ---------- Optimizer Step ----------
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip_norm)
            optimizer.step()
            
            profiler.step()
            step += 1
            
            # ---------- Logging ----------
            # loss_accum is already the mean loss across micro-batches
            # (each micro-batch loss was divided by grad_accum_steps).
            # Sync loss to CPU only at log intervals to avoid flushing the
            # GPU pipeline every micro-step.
            if (train_config.device == "cpu") or (step % 10 == 0):
                actual_loss = loss_accum.item()
                elapsed = time.time() - start_time
                log_interval_steps = 10 if train_config.device == "cuda" else 1
                total_tokens_processed = train_config.tokens_per_step * log_interval_steps
                tokens_per_sec = total_tokens_processed / elapsed if elapsed > 0 else 0
                dataset_tokens = {name: download_stats.get_tokens(name) for name in download_stats.names()}
                log_metrics(step, actual_loss, lr, tokens_per_sec, elapsed, "training_log.csv",
                            dataset_tokens=dataset_tokens)

                print(f"Step {step:6d}/{train_config.max_iters} | "
                      f"Loss: {actual_loss:.4f} | "
                      f"LR: {lr:.6f} | "
                      f"Throughput: {tokens_per_sec:.1f} tok/s")
                if dataset_tokens:
                    parts = []
                    for name, tokens in dataset_tokens.items():
                        rate = download_stats.get_rate(name)
                        parts.append(f"{name}={tokens/1e6:.2f}M tok ({rate/1e3:.1f}k tok/s)")
                    print(f"  Downloaded: {' | '.join(parts)}")
                start_time = time.time()
            
            # ---------- Checkpointing ----------
            if step % train_config.snapshot_interval == 0:
                save_checkpoint(model, optimizer, step, train_config.output_dir, tokenizer=tokenizer)  
    
    # ---------- 5. Final Save ----------
    save_checkpoint(model, optimizer, step, train_config.output_dir, tokenizer=tokenizer)
    
    # ---------- 6. Profiler Output ----------
    trace_path = os.path.join(train_config.profile_dir, "microgpt_trace.json")
    try:
        profiler.export_chrome_trace(trace_path)
        print(f"\n✓ Profile exported to: {trace_path}")
        sort_key = "cuda_time_total" if train_config.device == "cuda" else "cpu_time_total"
        print(profiler.key_averages().table(sort_by=sort_key, row_limit=15))
    except Exception as e:
        print(f"Profiler export skipped: {e}")
    
    print("\n✓ Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MicroGPT Training Script")
    parser.add_argument(
        "--preload",
        type=str,
        default=None,
        help="Path to a specific .safetensors checkpoint file to resume training "
             "from (e.g. ./snapshots/microgpt_step_5000.safetensors)."
    )
    args = parser.parse_args()
    train(preload_dir=args.preload)
