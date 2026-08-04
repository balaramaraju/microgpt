import torch
import tiktoken
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

def streaming_token_generator(dataset, block_size, tokenizer_name="gpt2"):
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    required_len = block_size + 1
    
    for row in dataset:
        text = row['text']
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        token_buffer = []
        token_buffer.extend(tokens)
        
        # Emit complete chunks from this document only.
        # The buffer is reset at each document boundary so no training chunk
        # ever spans two unrelated documents (prevents attention leakage).
        while len(token_buffer) >= required_len:
            chunk = token_buffer[:required_len]
            yield torch.tensor(chunk, dtype=torch.long)
            token_buffer = token_buffer[block_size:]
        
        # Discard any leftover tokens at the end of the document.
        # This guarantees every chunk is entirely within a single document.
        token_buffer = []

class TokenIterableDataset(IterableDataset):
    def __init__(self, hf_path, hf_name, split, block_size, tokenizer_name="gpt2"):
        super().__init__()
        self.hf_path = hf_path
        self.hf_name = hf_name
        self.split = split
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name
        
    def __iter__(self):
        dataset = load_dataset(self.hf_path, self.hf_name, split=self.split, streaming=True)
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is not None:
            dataset = dataset.shard(num_shards=worker_info.num_workers, index=worker_info.id)
            
        return streaming_token_generator(dataset, self.block_size, self.tokenizer_name)


class MultiTokenIterableDataset(IterableDataset):
    """
    Iterable dataset that cycles through multiple streaming datasets.
    
    Each dataset is wrapped in its own TokenIterableDataset and the iterators
    are round-robin interleaved so training sees a balanced mix of all sources.
    """
    def __init__(self, datasets, block_size, tokenizer_name="gpt2"):
        """
        Args:
            datasets: List of dicts, each with keys:
                - hf_path: HuggingFace dataset path (required)
                - hf_name: Dataset config/name (optional, None for default)
                - split: Dataset split (default "train")
            block_size: Sequence length for token chunks
            tokenizer_name: tiktoken encoding name
        """
        super().__init__()
        self.datasets = datasets
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name
        
    def __iter__(self):
        # Create an iterator for each dataset
        iterators = []
        for ds in self.datasets:
            hf_path = ds["hf_path"]
            # Support both "hf_name" and "name" keys
            hf_name = ds.get("hf_name", ds.get("name"))
            split = ds.get("split", "train")
            token_ds = TokenIterableDataset(
                hf_path, hf_name, split, self.block_size, self.tokenizer_name
            )
            iterators.append(iter(token_ds))
        
        # Round-robin between datasets
        while True:
            for idx, it in enumerate(iterators):
                try:
                    yield next(it)
                except StopIteration:
                    # Restart exhausted dataset iterator
                    ds = self.datasets[idx]
                    hf_path = ds["hf_path"]
                    # Support both "hf_name" and "name" keys
                    hf_name = ds.get("hf_name", ds.get("name"))
                    split = ds.get("split", "train")
                    token_ds = TokenIterableDataset(
                        hf_path, hf_name, split, self.block_size, self.tokenizer_name
                    )
                    iterators[idx] = iter(token_ds)
                    yield next(iterators[idx])


def build_dataloader(hf_path, hf_name, split, block_size, tokenizer_name="gpt2", batch_size=1, num_workers=0, pin_memory=True, persistent_workers=False):
    dataset = TokenIterableDataset(hf_path, hf_name, split, block_size, tokenizer_name)
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **kwargs)
    return dataloader


def build_multi_dataloader(datasets, block_size, tokenizer_name="gpt2", batch_size=1, num_workers=0, pin_memory=True, persistent_workers=False):
    """
    Build a dataloader that cycles through multiple streaming datasets.
    
    Args:
        datasets: List of dicts, each with keys:
            - hf_path: HuggingFace dataset path (required)
            - hf_name: Dataset config/name (optional, None for default)
            - split: Dataset split (default "train")
        block_size: Sequence length for token chunks
        tokenizer_name: tiktoken encoding name
        batch_size: Micro-batch size
        num_workers: Number of dataloader workers
        pin_memory: Whether to pin memory (CUDA)
        persistent_workers: Keep workers alive between epochs
    
    Returns:
        DataLoader that interleaves batches from all datasets
    """
    dataset = MultiTokenIterableDataset(datasets, block_size, tokenizer_name)
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **kwargs)
    return dataloader
