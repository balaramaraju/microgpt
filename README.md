# microgpt

A small educational GPT-style transformer implementation written in Python.

## Project overview

This project contains a compact PyTorch implementation of a GPT-like model with:

- a configurable transformer architecture
- self-attention and feed-forward blocks
- a lightweight verification test

## Installation

Install the package in editable mode for development:

```bash
py -m pip install -e .[dev]
```

You can also install the runtime dependencies with:

```bash
py -m pip install -r requirements.txt
```

## Running tests

Run the verification test with:

```bash
py -m pytest -q .\src\tests\test_gpt.py
```