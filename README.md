# microgpt

A high-performance, secure, and educational GPT-style transformer engine written in Python and optimized for low-level systems execution.

---

##  Architectural Core Features

- **Hardware-Aware Layout:** Employs Pre-LayerNorm topology, weight-tying, and a vocabulary size padded out to exactly `50,304` to perfectly align with 64/128-bit NVIDIA Tensor Core vector lanes.
- **Zero-Copy Streaming Ingestion:** `dataloader.py` implements an on-the-fly streaming pipeline targeting the 10 Billion Token sample of `HuggingFaceFW/fineweb-edu` (`sample-10BT`). It tokenizes via `tiktoken` (gpt2 encoding) dynamically, bypassing high host-RAM overhead.
- **Dynamic Optimization Schedule:** Features a dynamic Cosine Learning Rate Decay Scheduler with a 500-iteration warmup phase to cool down step sizes from `6e-4` to `6e-5` over long-duration training windows.
- **Secure Serialization Layer:** Replaces dangerous, vulnerable Python `pickle` formats (`torch.save`) with secure, unpickled, cross-process memory-mapped `safetensors` snapshot exports (`save_model`) that natively preserve weight-tying relationships.
- **Dynamic Precision Compute Plane:** Automatically detects hardware environments to trigger TensorFloat-32 (TF32) global matrix multiplication flags and `bfloat16` Automatic Mixed Precision (`torch.amp`) when running on a CUDA core plane.

---

##  Project Structure & Layout

```text
microgpt/
├── .gitignore               # Protects workspace from dumping raw local weights
├── pyproject.toml           # Unified setuptools layout configuration package
├── src/
│   ├── __init__.py          # Exposes root package imports (MicroGPT, Config, etc.)
│   ├── train.py             # Dual-plane training pipeline (25k GPU steps / 5 CPU steps)
│   ├── data/
│   │   ├── __init__.py      # Exposes streaming dataloader factory engines
│   │   └── dataloader.py    # Zero-copy 1D contiguous token streaming dataloader
│   ├── models/
│   │   ├── __init__.py
│   │   └── gpt.py           # Core 124M custom transformer structural definitions
│   └── tests/
│       ├── test_gpt.py      # Basic model structural shape validation tests
│       └── test_dataloader.py # Sequence shifting offset math verification tests
```

---

##  Local Verification & Development

### 1. Installation
Install the project codebase locally in editable mode alongside required production and development dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -e .[dev]
```

### 2. Run Automation Tests
Verify the autoregressive `block_size + 1` window offset shifting math and model layer compatibility dimensions before staging commits:

```bash
pytest -v
```

### 3. Local CPU Smoke Test
Run the unified training script locally. On a CPU plane, it automatically scales down to a micro toy configuration to test structural paths and `.contiguous()` tensor strides end-to-end within 60 seconds:

```bash
python src/train.py
```

---

##  Cloud Deployment Strategy: RunPod (RTX 4090)

To train the full **124-Million parameter model** footprint down to low cross-entropy convergence thresholds cheaply, utilize a **RunPod Community Cloud** instance equipped with an **NVIDIA RTX 4090 (24GB VRAM)** at roughly **~$0.34/hour**.

### Step 1: Initialize the Remote Instance Pod
1. Deploy an **RTX 4090** pod on RunPod using the official **PyTorch Template** (`pytorch/pytorch:latest` or matching CUDA 12+ configurations).
2. Open the browser web terminal or securely connect via SSH link.

### Step 2: Synchronize and Configure the Repository
Pull down your repository branch, initialize your dependencies, and register the absolute local routes across the system:

```bash
# Clone and enter the system workspace
git clone https://github.com
cd microgpt

# Setup an isolated, clean virtual environment core
python3 -m venv .venv
source .venv/bin/activate

# Execute editable package assembly tracking rules
pip install --upgrade pip setuptools wheel
pip install -e .
```

### Step 3: Launch High-Throughput Production Optimization
Fire up the execution engine. The training script will instantly detect the remote NVIDIA core, enable asynchronous memory transfers via pinned host pages, activate `bfloat16` mixed precision, initiate the 500-step LR warmup, and execute over **25,000 steps** processing ~210 million tokens:

```bash
python src/train.py
```

### Step 4: Track Progress & Recover Checkpoints
- Continuous logs print diagnostic metrics and active learning rates every **10 iterations**.
- Secure snapshots are dumped automatically every **1,000 steps** directly into `./snapshots/` via `safetensors`.
- Expected final convergence loss: **~2.40 to ~2.60**.

---

## License
This project engine is open-source software licensed under the **MIT License**.
