"""Unit tests verifying Lab 2 component freezing, LoRA isolation, collator masking, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import GraniteDoclingOCRCollator, find_subsequence_end
from src.metrics import clean_ocr_output, compute_ocr_metrics
from src.model_factory import (
    audit_model_components,
    configure_freezing_for_experiment,
    load_processor,
    verify_experiment_constraints,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO_ROOT / "configs" / "experiment_config.yaml")


@pytest.fixture(scope="module")
def tiny_idefics3_config(cfg):
    """Build a tiny Idefics3Config mirroring Granite-Docling-258M structure for fast CPU unit tests."""
    full_cfg = AutoConfig.from_pretrained(cfg.model.model_id)
    full_cfg.vision_config.num_hidden_layers = 1
    full_cfg.vision_config.hidden_size = 64
    full_cfg.vision_config.intermediate_size = 128
    full_cfg.vision_config.num_attention_heads = 4
    full_cfg.vision_config.image_size = 64
    full_cfg.vision_config.patch_size = 16

    full_cfg.text_config.num_hidden_layers = 2
    full_cfg.text_config.hidden_size = 64
    full_cfg.text_config.intermediate_size = 128
    full_cfg.text_config.num_attention_heads = 4
    full_cfg.text_config.num_key_value_heads = 2
    full_cfg.text_config.head_dim = 16
    full_cfg.text_config.vocab_size = 1024
    full_cfg.text_config.pad_token_id = 0
    full_cfg.text_config.bos_token_id = 1
    full_cfg.text_config.eos_token_id = 2
    full_cfg.vocab_size = 1024
    full_cfg.pad_token_id = 0
    full_cfg.bos_token_id = 1
    full_cfg.eos_token_id = 2
    full_cfg.image_token_id = 3
    return full_cfg


@pytest.mark.parametrize("exp_id", ["E0", "E1", "E2", "E3"])
def test_freezing_and_lora_isolation(exp_id, cfg, tiny_idefics3_config):
    """Verify exact Table 1 freezing masks and confirm E3 LoRA NEVER touches vision_model or connector."""
    model = AutoModelForImageTextToText.from_config(tiny_idefics3_config)
    configured = configure_freezing_for_experiment(model, exp_id, cfg)
    audit = audit_model_components(configured)
    verify_experiment_constraints(exp_id, audit)

    if exp_id == "E3":
        # Double-check zero LoRA modules exist inside vision_model or connector
        core = configured.base_model.model
        vision_lora = [n for n, _ in core.model.vision_model.named_modules() if "lora" in n.lower()]
        conn_lora = [n for n, _ in core.model.connector.named_modules() if "lora" in n.lower()]
        text_lora = [n for n, _ in core.model.text_model.named_modules() if "lora" in n.lower()]
        assert len(vision_lora) == 0, f"Unexpected vision LoRA modules: {vision_lora}"
        assert len(conn_lora) == 0, f"Unexpected connector LoRA modules: {conn_lora}"
        assert len(text_lora) > 0, "Expected LoRA modules inside text_model"


def test_clean_ocr_output_and_metrics():
    raw = "<doctag><text><loc_10><loc_20>Hello   world!</text></doctag>"
    assert clean_ocr_output(raw) == "Hello world!"

    metrics = compute_ocr_metrics(
        predictions=[raw, "A quick brown fox"],
        references=["Hello world!", "A quick brown dog"],
    )
    assert metrics["exact_match"] == pytest.approx(0.5)
    assert 0.0 < metrics["cer"] < 0.2
    assert 0.0 < metrics["wer"] < 0.3


def test_find_subsequence_end():
    assert find_subsequence_end([1, 2, 3, 4, 5], [3, 4]) == 4
    assert find_subsequence_end([1, 2, 3], [9, 9]) == -1


def test_collator_preserves_eos_and_masks_prompt(cfg):
    """Ensure collator masks prompt/padding with -100 while preserving target text + EOS token."""
    processor = load_processor(cfg)
    collator = GraniteDoclingOCRCollator(processor=processor, prompt=cfg.model.prompt)

    samples = [
        {"image": Image.new("RGB", (256, 128), color=(255, 255, 255)), "text": "Short line"},
        {"image": Image.new("RGB", (384, 128), color=(255, 255, 255)), "text": "A slightly longer handwritten line"},
    ]
    batch = collator(samples)

    assert "labels" in batch
    assert batch["labels"].shape == batch["input_ids"].shape

    eos_id = processor.tokenizer.eos_token_id
    for i, sample in enumerate(samples):
        labels_i = batch["labels"][i]
        mask_i = batch["attention_mask"][i]
        # Padding positions must be -100
        assert torch.all(labels_i[mask_i == 0] == -100)
        # Active target tokens must decode to ground-truth text AND include EOS token!
        active_tokens = labels_i[labels_i != -100].tolist()
        assert eos_id in active_tokens, "EOS token was accidentally masked out!"
        decoded = processor.tokenizer.decode(active_tokens, skip_special_tokens=True).strip()
        assert decoded == sample["text"]


def test_generated_notebook_valid_syntax():
    """Verify the generated Colab submission notebook parses cleanly and all code cells are valid Python."""
    import ast
    import nbformat

    nb_path = REPO_ROOT / "notebooks" / "Lab2_Granite_Docling_Handwritten_OCR.ipynb"
    assert nb_path.exists(), "Submission notebook was not generated."
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 20

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        lines = [
            line for line in cell.source.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        src = "\n".join(lines)
        ast.parse(src, filename=f"notebook_cell_{idx}")

