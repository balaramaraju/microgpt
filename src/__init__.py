# src/__init__.py
from .data.dataloader import build_dataloader, build_multi_dataloader, TokenIterableDataset, MultiTokenIterableDataset
from .models import MicroGPT
from .config import ModelConfig, TrainingConfig, get_configs, print_config_summary
from .utils import (
    get_learning_rate,
    save_checkpoint,
    load_checkpoint,
    setup_profiler,
    export_profiler_results,
    format_time,
    calculate_throughput
)

# Backward compatibility
GPTConfig = ModelConfig

__all__ = [
    "build_dataloader",
    "build_multi_dataloader",
    "TokenIterableDataset",
    "MultiTokenIterableDataset",
    "MicroGPT",
    "ModelConfig",
    "TrainingConfig",
    "GPTConfig",
    "get_configs",
    "print_config_summary",
    "get_learning_rate",
    "save_checkpoint",
    "load_checkpoint",
    "setup_profiler",
    "export_profiler_results",
    "format_time",
    "calculate_throughput",
]
