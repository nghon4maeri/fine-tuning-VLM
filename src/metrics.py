"""OCR evaluation metrics (CER, WER, Exact Match), DocTags cleaning, and latency benchmarking."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Sequence

import jiwer
import numpy as np
import torch
from datasets import Dataset
from PIL import Image
from tqdm.auto import tqdm

from src.config import ExperimentConfig
from src.dataset import build_user_messages

_DOCTAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_ocr_output(text: str) -> str:
    """Deterministically normalize OCR output across all experiments (E0-E4).

    Strips DocTags structural markup (e.g. <doctag>, <text>, <loc_123>) that
    Granite-Docling emits zero-shot, and normalizes whitespace.
    """
    if not text:
        return ""
    cleaned = _DOCTAG_PATTERN.sub(" ", text)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def compute_ocr_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, float]:
    """Compute CER, WER, and Exact Match Accuracy on paired prediction/reference lists."""
    assert len(predictions) == len(references) and len(predictions) > 0, (
        "predictions and references must be non-empty and equal length"
    )

    norm_preds = [clean_ocr_output(p) for p in predictions]
    norm_refs = [clean_ocr_output(r) for r in references]

    cer_val = float(jiwer.cer(norm_refs, norm_preds))
    wer_val = float(jiwer.wer(norm_refs, norm_preds))
    exact_matches = sum(p == r for p, r in zip(norm_preds, norm_refs))
    exact_match_acc = float(exact_matches / len(norm_refs))

    return {
        "cer": cer_val,
        "wer": wer_val,
        "exact_match": exact_match_acc,
        "cer_pct": cer_val * 100.0,
        "wer_pct": wer_val * 100.0,
        "exact_match_pct": exact_match_acc * 100.0,
    }


@torch.inference_mode()
def predict_single_image(
    model: Any,
    processor: Any,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int,
    device: str | torch.device,
) -> tuple[str, float]:
    """Run deterministic greedy inference on one image and return (raw_text, latency_ms)."""
    img = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
    msgs = build_user_messages(prompt)
    prompt_text = processor.apply_chat_template(msgs, add_generation_prompt=True)

    inputs = processor(text=[prompt_text], images=[[img]], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    new_tokens = generated_ids[0, prompt_len:]
    raw_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return raw_text, latency_ms


def evaluate_model_on_test_set(
    model: Any,
    processor: Any,
    test_dataset: Dataset,
    cfg: ExperimentConfig,
    device: str | torch.device | None = None,
    desc: str = "Evaluating",
) -> Dict[str, Any]:
    """Evaluate a model on the full test split with identical greedy decoding & latency timing."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    # Warm-up passes excluded from average inference latency measurement
    warmup_n = min(cfg.evaluation.latency_warmup_samples, len(test_dataset))
    for i in range(warmup_n):
        _ = predict_single_image(
            model=model,
            processor=processor,
            image=test_dataset[i]["image"],
            prompt=cfg.model.prompt,
            max_new_tokens=cfg.evaluation.max_new_tokens,
            device=device,
        )

    raw_predictions: List[str] = []
    clean_predictions: List[str] = []
    references: List[str] = []
    latencies_ms: List[float] = []

    for i in tqdm(range(len(test_dataset)), desc=desc):
        sample = test_dataset[i]
        raw_pred, lat_ms = predict_single_image(
            model=model,
            processor=processor,
            image=sample["image"],
            prompt=cfg.model.prompt,
            max_new_tokens=cfg.evaluation.max_new_tokens,
            device=device,
        )
        raw_predictions.append(raw_pred)
        clean_predictions.append(clean_ocr_output(raw_pred))
        references.append(str(sample["text"]).strip())
        latencies_ms.append(lat_ms)

    metrics = compute_ocr_metrics(clean_predictions, references)
    metrics["avg_inference_latency_ms"] = float(np.mean(latencies_ms))
    metrics["std_inference_latency_ms"] = float(np.std(latencies_ms))
    metrics["p95_inference_latency_ms"] = float(np.percentile(latencies_ms, 95))

    return {
        "metrics": metrics,
        "raw_predictions": raw_predictions,
        "predictions": clean_predictions,
        "references": references,
        "latencies_ms": latencies_ms,
    }
