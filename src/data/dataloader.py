import torch
import tiktoken

from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

def streaming_token_generator(dataset, block_size, tokenizer_name="gpt2"):
   tokenizer = tiktoken.get_encoding(tokenizer_name)
   token_buffer =[]

   for row in dataset:
       text = row['text']
       tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
       token_buffer.extend(tokens)

       while len(token_buffer) >= block_size + 1:
           chunk = token_buffer[:block_size +1 ]
           yield torch.tensor(chunk, dtype=torch.long)
           token_buffer = token_buffer[block_size:]

class TokenIterableDataset(IterableDataset):
    def __init__(self, hf_path, hf_name,split, block_size, tokenizer_name="gpt2"):
        super().__init__()
        self.hf_path = hf_path
        self.hf_name = hf_name
        self.split = split
        self.block_size = block_size
        self.tokenizer_name = tokenizer_name

    def __iter__(self):
        dataset = load_dataset(self.hf_path, self.hf_name, split=self.split, streaming=True)
        return streaming_token_generator(dataset, self.block_size, self.tokenizer_name)

           

def build_dataloader(hf_path, hf_name, split, block_size, tokenizer_name="gpt2", batch_size=1):
    dataset = TokenIterableDataset(hf_path, hf_name, split, block_size, tokenizer_name)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=0, pin_memory=True)
    return dataloader