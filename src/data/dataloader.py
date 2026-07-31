import torch
import tiktoken

from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

def streaming_token_generator(dataset, block_size, tokenizer_name="gpt2", worker_id=0, num_workers=1):
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    token_buffer = []

    for idx, row in enumerate(dataset):
        if num_workers > 1 and (idx % num_workers != worker_id):
            continue
        text = row['text']
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        token_buffer.extend(tokens)

        while len(token_buffer) >= block_size + 1:
            chunk = token_buffer[:block_size + 1]
            yield torch.tensor(chunk, dtype=torch.long)
            token_buffer = token_buffer[block_size:]

class TokenIterableDataset(IterableDataset):
    def __init__(self, hf_path, hf_name, split, block_size, tokenizer_name="gpt2"):
        super().__init__()
        self.hf_path = hf_path
        self.hf_name = hf_name
        self.split = split
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        dataset = load_dataset(self.hf_path, self.hf_name, split=self.split, streaming=True)
        return streaming_token_generator(dataset, self.block_size, self.tokenizer_name, worker_id=worker_id, num_workers=num_workers)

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