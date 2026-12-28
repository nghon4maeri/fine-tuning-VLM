"""Configuration loader and reproducibility helpers for Lab 2."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml


@dataclass
class ModelConfig:
    model_id: str = "ibm-granite/granite-docling-258M"
    prompt: str = "Convert this page to docling."
    image_longest_edge: int = 1024
    do_image_splitting: bool = True
    dtype_policy: str = "auto_t4_safe"
    force_float32_on_t4: bool = True
    attn_implementation: str = "eager"


@dataclass
class DatasetConfig:
    name: str = "Teklia/IAM-line"
    train_samples: Optional[int] = 1200
    val_samples: Optional[int] = 200
    test_samples: Optional[int] = 300
    max_label_length: int = 128


@dataclass
class TrainingConfig:
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    save_strategy: str = "no"
    gradient_checkpointing: bool = False
    dataloader_num_workers: int = 2
    learning_rates: Dict[str, float] = field(
        default_factory=lambda: {
            "E1": 5.0e-5,
            "E2": 5.0e-5,
            "E3": 2.0e-4,
            "E4": 2.0e-4,
        }
    )


@dataclass
class LoraConfigSpec:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules_regex: str = (
        r".*text_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )


@dataclass
class QLoraConfigSpec:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    skip_modules: List[str] = field(
        default_factory=lambda: [
            "vision_model",
            "connector",
            "model.vision_model",
            "model.connector",
            "lm_head",
        ]
    )


@dataclass
class EvaluationConfig:
    max_new_tokens: int = 96
    do_sample: bool = False
    num_beams: int = 1
    latency_warmup_samples: int = 5
    qualitative_sample_indices: List[int] = field(
        default_factory=lambda: [0, 7, 15, 28, 42]
    )


@dataclass
class ConstraintsConfig:
    min_full_ft_vram_gb: float = 4.0
    max_gpu_vram_gb: float = 16.0


@dataclass
class PathsConfig:
    output_dir: str = "outputs"
    results_dir: str = "results"


@dataclass
class ExperimentConfig:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    lora: LoraConfigSpec = field(default_factory=LoraConfigSpec)
    qlora: QLoraConfigSpec = field(default_factory=QLoraConfigSpec)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    return ExperimentConfig(
        seed=raw.get("seed", 42),
        model=ModelConfig(**raw.get("model", {})),
        dataset=DatasetConfig(**raw.get("dataset", {})),
        training=TrainingConfig(**raw.get("training", {})),
        lora=LoraConfigSpec(**raw.get("lora", {})),
        qlora=QLoraConfigSpec(**raw.get("qlora", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        constraints=ConstraintsConfig(**raw.get("constraints", {})),
        paths=PathsConfig(**raw.get("paths", {})),
    )


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
