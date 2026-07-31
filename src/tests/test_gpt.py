# test_gpt.py
import torch
from src.models.gpt import GPTConfig, MicroGPT


def test_microgpt_structure():
    config = GPTConfig()
    model = MicroGPT(config)

    total_params = sum(p.numel() for p in model.parameters())
    assert 124_000_000 <= total_params <= 125_000_000

    mock_x = torch.randint(0, config.vocab_size, (2, 256))
    mock_y = torch.randint(0, config.vocab_size, (2, 256))

    logits, loss = model(mock_x, mock_y)
    assert logits.shape == (512, config.vocab_size)
    assert loss is not None

    loss.backward()


if __name__ == "__main__":
    test_microgpt_structure()
