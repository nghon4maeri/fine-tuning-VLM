"""Model builder for E0-E4 configurations and strict component freezing audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

from src.config import ExperimentConfig

EXPERIMENT_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "E0": {
        "name": "E0 - Zero-shot",
        "vision_encoder": "Frozen",
        "connector": "Frozen",
        "llm": "Frozen",
    },
    "E1": {
        "name": "E1 - Full fine-tuning",
        "vision_encoder": "Trainable",
        "connector": "Trainable",
        "llm": "Trainable",
    },
    "E2": {
        "name": "E2 - Partial fine-tuning",
        "vision_encoder": "Frozen",
        "connector": "Trainable",
        "llm": "Trainable",
    },
    "E3": {
        "name": "E3 - LoRA",
        "vision_encoder": "Frozen",
        "connector": "Frozen",
        "llm": "LoRA",
    },
    "E4": {
        "name": "E4 - QLoRA",
        "vision_encoder": "Frozen",
        "connector": "Frozen",
        "llm": "4-bit + LoRA",
    },
}


@dataclass
class ComponentAudit:
    total_params: int
    trainable_params: int
    quantized_linear_layers: int

    @property
    def trainable_pct(self) -> float:
        return (100.0 * self.trainable_params / self.total_params) if self.total_params else 0.0


def load_processor(cfg: ExperimentConfig) -> Any:
    """Load the Granite-Docling processor with consistent preprocessing settings."""
    processor = AutoProcessor.from_pretrained(cfg.model.model_id)
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = cfg.model.do_image_splitting
        processor.image_processor.size = {"longest_edge": cfg.model.image_longest_edge}
    return processor


def resolve_runtime_dtype(cfg: ExperimentConfig, for_qlora_compute: bool = False) -> torch.dtype:
    """Select a numerically safe dtype for the current GPU.

    NVIDIA T4 (SM 7.5) lacks native bfloat16 and Granite-Docling-258M exhibits
    fp16 overflow (repeating '!!!!!!') on T4. Therefore we default to float32 on T4.
    """
    if not torch.cuda.is_available():
        return torch.float32

    major, _ = torch.cuda.get_device_capability(0)
    is_t4_or_older = major < 8

    if for_qlora_compute:
        return torch.float32 if is_t4_or_older else torch.bfloat16

    if cfg.model.force_float32_on_t4 and is_t4_or_older:
        return torch.float32
    if cfg.model.dtype_policy == "float32":
        return torch.float32
    return torch.bfloat16 if not is_t4_or_older else torch.float32


def _unwrap_idefics3(model: nn.Module) -> nn.Module:
    """Return the underlying Idefics3ForConditionalGeneration module."""
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    return base


def _is_4bit_linear(module: nn.Module) -> bool:
    return module.__class__.__name__ == "Linear4bit"


def audit_model_components(model: nn.Module) -> Dict[str, ComponentAudit]:
    """Audit parameter trainability and 4-bit quantization per VLM component."""
    core = _unwrap_idefics3(model)
    components = {
        "vision_model": core.model.vision_model,
        "connector": core.model.connector,
        "text_model": core.model.text_model,
        "lm_head": core.lm_head,
    }
    report: Dict[str, ComponentAudit] = {}
    for name, sub in components.items():
        total = sum(p.numel() for p in sub.parameters())
        trainable = sum(p.numel() for p in sub.parameters() if p.requires_grad)
        q_layers = sum(1 for m in sub.modules() if _is_4bit_linear(m))
        report[name] = ComponentAudit(
            total_params=total,
            trainable_params=trainable,
            quantized_linear_layers=q_layers,
        )
    return report


def verify_experiment_constraints(
    experiment_id: str, audit: Dict[str, ComponentAudit]
) -> None:
    """Assert that the constructed model strictly obeys Table 1 of Lab 2."""
    v = audit["vision_model"]
    c = audit["connector"]
    t = audit["text_model"]

    if experiment_id == "E0":
        assert v.trainable_params == 0, "E0: vision_model must be frozen"
        assert c.trainable_params == 0, "E0: connector must be frozen"
        assert t.trainable_params == 0, "E0: text_model must be frozen"
    elif experiment_id == "E1":
        assert v.trainable_params == v.total_params, "E1: vision_model must be fully trainable"
        assert c.trainable_params == c.total_params, "E1: connector must be fully trainable"
        assert t.trainable_params == t.total_params, "E1: text_model must be fully trainable"
    elif experiment_id == "E2":
        assert v.trainable_params == 0, "E2: vision_model must be frozen"
        assert c.trainable_params == c.total_params, "E2: connector must be trainable"
        assert t.trainable_params == t.total_params, "E2: text_model must be trainable"
    elif experiment_id == "E3":
        assert v.trainable_params == 0, "E3: vision_model must be frozen (no vision LoRA!)"
        assert c.trainable_params == 0, "E3: connector must be frozen"
        assert 0 < t.trainable_params < t.total_params, "E3: text_model must train LoRA adapters only"
        assert t.quantized_linear_layers == 0, "E3: text_model must not be 4-bit quantized"
    elif experiment_id == "E4":
        assert v.trainable_params == 0, "E4: vision_model must be frozen"
        assert c.trainable_params == 0, "E4: connector must be frozen"
        assert 0 < t.trainable_params < t.total_params, "E4: text_model must train LoRA adapters only"
        assert v.quantized_linear_layers == 0, "E4: vision_model must not be quantized"
        assert c.quantized_linear_layers == 0, "E4: connector must not be quantized"
        assert t.quantized_linear_layers > 0, "E4: text_model linear layers must be 4-bit quantized"
    else:
        raise ValueError(f"Unknown experiment_id: {experiment_id}")


def format_audit_table(experiment_id: str, audit: Dict[str, ComponentAudit]) -> str:
    """Return a readable summary table of component trainability and quantization."""
    lines = [
        f"=== Parameter Audit: {EXPERIMENT_DESCRIPTIONS[experiment_id]['name']} ===",
        f"{'Component':<15} {'Total Params':>14} {'Trainable':>14} {'Train %':>9} {'4-bit Layers':>13}",
        "-" * 70,
    ]
    for comp_name, info in audit.items():
        lines.append(
            f"{comp_name:<15} {info.total_params:>14,} {info.trainable_params:>14,} "
            f"{info.trainable_pct:>8.2f}% {info.quantized_linear_layers:>13}"
        )
    return "\n".join(lines)


def configure_freezing_for_experiment(
    model: nn.Module,
    experiment_id: str,
    cfg: ExperimentConfig,
) -> nn.Module:
    """Apply exact freezing / LoRA wrapping to an already-loaded model.

    Separated from `from_pretrained` so unit tests can verify E0-E3 without downloading weights.
    """
    if experiment_id == "E0":
        for p in model.parameters():
            p.requires_grad = False
        return model

    if experiment_id == "E1":
        for p in model.parameters():
            p.requires_grad = True
        return model

    if experiment_id == "E2":
        for p in model.parameters():
            p.requires_grad = True
        for p in model.model.vision_model.parameters():
            p.requires_grad = False
        return model

    if experiment_id in ("E3", "E4"):
        # Freeze all base parameters first
        for p in model.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.lora_alpha,
            lora_dropout=cfg.lora.lora_dropout,
            bias=cfg.lora.bias,
            target_modules=cfg.lora.target_modules_regex,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)
        return peft_model

    raise ValueError(f"Unsupported experiment_id: {experiment_id}")


def build_model_for_experiment(
    experiment_id: str,
    cfg: ExperimentConfig,
    device: str | torch.device | None = None,
) -> Tuple[nn.Module, Dict[str, ComponentAudit]]:
    """Load ibm-granite/granite-docling-258M and configure it for E0, E1, E2, E3, or E4."""
    if experiment_id not in EXPERIMENT_DESCRIPTIONS:
        raise ValueError(f"Invalid experiment_id '{experiment_id}'. Choose from E0..E4.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if experiment_id == "E4":
        compute_dtype = resolve_runtime_dtype(cfg, for_qlora_compute=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=cfg.qlora.load_in_4bit,
            bnb_4bit_quant_type=cfg.qlora.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.qlora.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_skip_modules=list(cfg.qlora.skip_modules),
        )
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.model.model_id,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map={"": 0} if torch.cuda.is_available() else None,
            attn_implementation=cfg.model.attn_implementation,
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.training.gradient_checkpointing,
        )
        model = configure_freezing_for_experiment(model, "E4", cfg)
    else:
        runtime_dtype = resolve_runtime_dtype(cfg, for_qlora_compute=False)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.model.model_id,
            torch_dtype=runtime_dtype,
            attn_implementation=cfg.model.attn_implementation,
        )
        model = configure_freezing_for_experiment(model, experiment_id, cfg)
        model = model.to(device)

    model.config.use_cache = experiment_id == "E0"
    audit = audit_model_components(model)
    verify_experiment_constraints(experiment_id, audit)
    return model, audit
