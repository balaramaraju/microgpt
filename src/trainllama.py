import os
import tiktoken
import torch
import time
import torch.nn as nn

# Fix CUDA memory fragmentation by using expandable segments
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from src.config import LlamaConfig , LocalLlamaConfig
from src.models.llama import Llama
from transformers import AutoTokenizer
from src.data.dataloader import build_dataloader, DownloadStats
from torch.profiler import profile, record_function, ProfilerActivity, schedule

# Enable TF32 for FP32 matmuls (good practice even with AMP)
torch.set_float32_matmul_precision('high')

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# A100 BF16/FP16 peak FLOPS (312 TFLOPs)
A100_PEAK_FLOPS = 312e12


def train_with_profile():
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    print("LLaMA Tokenizer loaded successfully.")
    
    config = LlamaConfig()
    config.vocab_size = len(tokenizer)  
    
    model = Llama(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Llama model initialized successfully with {n_params} parameters.")
    print(f"Model vocab size configured to: {config.vocab_size}")
    
    # Enable torch.compile for optimal performance (CUDA only)
    if device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")
        print("torch.compile enabled with mode='reduce-overhead'")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) 
    criterion = torch.nn.CrossEntropyLoss()

    stats = DownloadStats()
    dataloader = build_dataloader(
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        block_size=config.max_seq_len,  
        batch_size=8,                   # Reduced to 8 to avoid OOM with 0.8B model + large vocab
        tokenizer=tokenizer,
        num_workers=4,            
        pin_memory=False,         
        persistent_workers=False,
        stats=stats
    )

    print("\nStarting actual training loop with PyTorch Profiler...")
    
    prof_schedule = schedule(
        skip_first=10,
        wait=5,
        warmup=1,
        active=5,
        repeat=1
    )

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],  # Capture both CPU and CUDA
        schedule=prof_schedule,
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/llama_profile'),
        record_shapes=True,
        profile_memory=False,  
        with_stack=False       
    ) as prof:
        
        start_total = time.perf_counter()
        start_fetch = time.perf_counter()
        
        for batch_idx, batch_raw in enumerate(dataloader):
            fetch_time = time.perf_counter() - start_fetch
            print(f"\n--- Batch {batch_idx} (Profiler Step) ---")
            print(f"Data Fetch Time: {fetch_time:.4f} seconds")
            
            start_process = time.perf_counter()
            
            x = batch_raw[:, :-1].to(device)  
            y = batch_raw[:, 1:].to(device)   
            
            optimizer.zero_grad()
            
            with record_function("forward_pass"):
                # AMP: bfloat16 autocast for compute on Tensor Cores
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits, _ = model(x)
                    loss = criterion(logits.reshape(-1, config.vocab_size), y.reshape(-1))
                
            with record_function("backward_pass"):
                loss.backward()
                
            with record_function("optimizer_step"):
                optimizer.step()
                
            process_time = time.perf_counter() - start_process
            print(f"Loss: {loss.item():.4f} | Training Step Time: {process_time:.4f} seconds")
            
            # Compute and print MFU every 5 steps after warmup
            if batch_idx >= 5 and batch_idx % 5 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()  # Ensure accurate timing
                step_time = time.perf_counter() - start_process
                tokens_per_sec = (8 * config.max_seq_len) / step_time
                flops_per_token = 6 * n_params
                achieved_flops = flops_per_token * tokens_per_sec
                mfu = (achieved_flops / A100_PEAK_FLOPS) * 100
                print(f"📈 MFU: {mfu:.2f}% | Tokens/sec: {tokens_per_sec:.2f} | Achieved FLOPS: {achieved_flops/1e12:.2f} TFLOPs")
            
            prof.step()
            
            if batch_idx >= 20: 
                break
                
            start_fetch = time.perf_counter()

        print("\n" + "=" * 60)
        print("📊 PyTorch Profiler Summary (Top 15 Operators by CUDA Time)")
        print("=" * 60)
        
        # Sort by CUDA time to see GPU kernel execution times
        print(prof.key_averages().table(
            sort_by="cuda_time_total", 
            row_limit=15
        ))
        
        print("=" * 60)
        print("💡 Tip: The 'Self CUDA' column shows time spent IN the operator on GPU, not its children.")
        print("=" * 60 + "\n")
            
        total_time = time.perf_counter() - start_total
        print(f"\nTotal Profiled Run Execution Time: {total_time:.4f} seconds")
        print("Profile trace logs successfully saved to './log/llama_profile'")


if __name__ == "__main__":
    train_with_profile()