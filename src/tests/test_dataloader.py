# test_dataloader.py
import torch
from src.data.dataloader import streaming_token_generator


class MockDataset:
    """A mock dataset with clearly distinct documents."""
    def __init__(self, docs):
        self.docs = docs

    def __iter__(self):
        for doc in self.docs:
            yield {"text": doc}


def test_no_cross_document_leakage():
    """
    Verify that no training chunk spans two documents.

    Each document is a long, distinct string. If the token buffer were not
    reset at document boundaries, a chunk would contain tokens from two
    different documents. This test ensures every chunk is entirely within
    a single document.
    """
    # Two distinct documents, each long enough to produce multiple chunks
    doc_a = "alpha " * 200   # 200 repetitions of "alpha "
    doc_b = "beta " * 200    # 200 repetitions of "beta "

    dataset = MockDataset([doc_a, doc_b])
    block_size = 16  # small block size so each doc yields several chunks

    chunks = list(streaming_token_generator(dataset, block_size, tokenizer_name="gpt2"))

    # We should get chunks from both documents
    assert len(chunks) > 0

    # Decode each chunk and verify it contains only one document's content
    import tiktoken
    tokenizer = tiktoken.get_encoding("gpt2")

    for chunk in chunks:
        text = tokenizer.decode(chunk.tolist())
        # A chunk must not contain both "alpha" and "beta"
        has_alpha = "alpha" in text
        has_beta = "beta" in text
        assert not (has_alpha and has_beta), (
            f"Chunk spans two documents: {text[:80]}..."
        )


if __name__ == "__main__":
    test_no_cross_document_leakage()
    print("✓ test_no_cross_document_leakage passed")