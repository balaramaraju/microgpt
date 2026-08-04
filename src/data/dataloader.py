import time
import torch
import tiktoken
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset


class DownloadStats:
    """
    Tracks per-dataset token download counts and rates.

    Used to report how many tokens were downloaded/tokenized from each
    streaming dataset, and the download rate (tokens/sec).
    """
    def __init__(self):
        self._datasets = {}  # name -> {"tokens": int, "start_time": float}

    def register(self, name):
        if name not in self._datasets:
            self._datasets[name] = {"tokens": 0, "start_time": time.time()}

    def add_tokens(self, name, count):
        self.register(name)
        self._datasets[name]["tokens"] += count

    def get_tokens(self, name):
        self.register(name)
        return self._datasets[name]["tokens"]

    def get_rate(self, name):
        self.register(name)
        d = self._datasets[name]
        elapsed = time.time() - d["start_time"]
        return d["tokens"] / elapsed if elapsed > 0 else 0

    def names(self):
        return list(self._datasets.keys())

    def total_tokens(self):
        return sum(d["tokens"] for d in self._datasets.values())


def _short_label(hf_path):
    """Derive a short label from a HuggingFace dataset path."""
    return hf_path.split("/")[-1]


def streaming_token_generator(dataset, block_size, tokenizer_name="gpt2", stats=None, ds_name=None):
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    required_len = block_size + 1
    
    for row in dataset:
        text = row['text']
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        if stats is not None and ds_name is not None:
            stats.add_tokens(ds_name, len(tokens))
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
    def __init__(self, hf_path, hf_name, split, block_size, tokenizer_name="gpt2", stats=None, ds_name=None):
        super().__init__()
        self.hf_path = hf_path
        self.hf_name = hf_name
        self.split = split
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name
        self.stats = stats
        self.ds_name = ds_name
        
    def __iter__(self):
        dataset = load_dataset(self.hf_path, self.hf_name, split=self.split, streaming=True)
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is not None:
            dataset = dataset.shard(num_shards=worker_info.num_workers, index=worker_info.id)
            
        return streaming_token_generator(dataset, self.block_size, self.tokenizer_name, self.stats, self.ds_name)


class MultiTokenIterableDataset(IterableDataset):
    """
    Iterable dataset that cycles through multiple streaming datasets.
    
    Each dataset is wrapped in its own TokenIterableDataset and the iterators
    are round-robin interleaved so training sees a balanced mix of all sources.
    """
    def __init__(self, datasets, block_size, tokenizer_name="gpt2", stats=None):
        """
        Args:
            datasets: List of dicts, each with keys:
                - hf_path: HuggingFace dataset path (required)
                - hf_name: Dataset config/name (optional, None for default)
                - split: Dataset split (default "train")
            block_size: Sequence length for token chunks
            tokenizer_name: tiktoken encoding name
            stats: Optional DownloadStats instance for per-dataset tracking
        """
        super().__init__()
        self.datasets = datasets
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name
        self.stats = stats
        
    def __iter__(self):
        # Create an iterator for each dataset
        iterators = []
        for ds in self.datasets:
            hf_path = ds["hf_path"]
            # Support both "hf_name" and "name" keys
            hf_name = ds.get("hf_name", ds.get("name"))
            split = ds.get("split", "train")
            ds_name = _short_label(hf_path)
            token_ds = TokenIterableDataset(
                hf_path, hf_name, split, self.block_size, self.tokenizer_name,
                stats=self.stats, ds_name=ds_name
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
                    ds_name = _short_label(hf_path)
                    token_ds = TokenIterableDataset(
                        hf_path, hf_name, split, self.block_size, self.tokenizer_name,
                        stats=self.stats, ds_name=ds_name
                    )
                    iterators[idx] = iter(token_ds)
                    yield next(iterators[idx])


def build_dataloader(hf_path, hf_name, split, block_size, tokenizer_name="gpt2", batch_size=1, num_workers=0, pin_memory=True, persistent_workers=False, stats=None):
    dataset = TokenIterableDataset(hf_path, hf_name, split, block_size, tokenizer_name, stats=stats, ds_name=_short_label(hf_path))
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **kwargs)
    return dataloader


def build_multi_dataloader(datasets, block_size, tokenizer_name="gpt2", batch_size=1, num_workers=0, pin_memory=True, persistent_workers=False, stats=None):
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
        stats: Optional DownloadStats instance for per-dataset tracking
    
    Returns:
        DataLoader that interleaves batches from all datasets
    """
    dataset = MultiTokenIterableDataset(datasets, block_size, tokenizer_name, stats=stats)
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(dataset, **kwargs)
    return dataloader