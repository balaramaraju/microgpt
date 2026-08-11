import tiktoken
import torch
import time
import torch.nn as nn
from src.config import LlamaConfig , LocalLlamaConfig
from src.models.llama import Llama
from transformers import AutoTokenizer
from src.data.dataloader import build_dataloader, DownloadStats
from torch.profiler import profile, record_function, ProfilerActivity, schedule

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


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
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) 
    criterion = torch.nn.CrossEntropyLoss()

    stats = DownloadStats()
    dataloader = build_dataloader(
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        block_size=config.max_seq_len,  
        batch_size=8,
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
        activities=[ProfilerActivity.CPU],
        schedule=prof_schedule,
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/llama_cpu_profile'),
        record_shapes=True,
        profile_memory=True,  
        with_stack=True       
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
                logits, _ = model(x)
                loss = criterion(logits.reshape(-1, config.vocab_size), y.reshape(-1))
                
            with record_function("backward_pass"):
                loss.backward()
                
            with record_function("optimizer_step"):
                optimizer.step()
                
            process_time = time.perf_counter() - start_process
            print(f"Loss: {loss.item():.4f} | Training Step Time: {process_time:.4f} seconds")
            
            prof.step()
            
            if batch_idx >= 20: 
                break
                
            start_fetch = time.perf_counter()

        print("\n" + "=" * 60)
        print("📊 PyTorch Profiler Summary (Top 15 Operators by CPU Time)")
        print("=" * 60)
        
        # Sort by CPU time (since you are on CPU). 
        # If you move to GPU, add 'cuda_time_total' as well.
        print(prof.key_averages().table(
            sort_by="cpu_time_total", 
            row_limit=15
        ))
        
        # Optional: If you want to see the call stack breakdown (expensive, but insightful)
        # print(prof.key_averages(group_by_stack_n=5).table(sort_by="cpu_time_total", row_limit=10))
        
        print("=" * 60)
        print("💡 Tip: The 'Self CPU' column shows time spent IN the operator, not its children.")
        print("=" * 60 + "\n")
            
        total_time = time.perf_counter() - start_total
        print(f"\nTotal Profiled Run Execution Time: {total_time:.4f} seconds")
        print("Profile trace logs successfully saved to './log/llama_cpu_profile'")


if __name__ == "__main__":
    train_with_profile()