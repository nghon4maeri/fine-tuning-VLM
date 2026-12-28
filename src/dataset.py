"""Dataset loading, deterministic subsampling, EDA statistics, and VLM data collation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image

from src.config import ExperimentConfig


def load_ocr_splits(cfg: ExperimentConfig) -> DatasetDict:
    """Load Teklia/IAM-line and build reproducible train/validation/test partitions.

    All five experiments (E0-E4) consume the exact same returned DatasetDict.
    """
    raw = load_dataset(cfg.dataset.name)

    def _select_subset(split: Dataset, limit: Optional[int], seed: int) -> Dataset:
        # Filter out empty/whitespace-only transcriptions if any exist
        split = split.filter(lambda x: bool(x["text"] and str(x["text"]).strip()))
        if limit is not None and limit < len(split):
            split = split.shuffle(seed=seed).select(range(limit))
        return split

    return DatasetDict(
        {
            "train": _select_subset(raw["train"], cfg.dataset.train_samples, cfg.seed),
            "validation": _select_subset(
                raw["validation"], cfg.dataset.val_samples, cfg.seed + 1
            ),
            "test": _select_subset(raw["test"], cfg.dataset.test_samples, cfg.seed + 2),
        }
    )


def compute_dataset_statistics(splits: DatasetDict) -> Dict[str, Dict[str, Any]]:
    """Compute descriptive statistics for the Dataset Introduction section."""
    stats: Dict[str, Dict[str, Any]] = {}
    for split_name, ds in splits.items():
        texts = [str(t).strip() for t in ds["text"]]
        char_lens = [len(t) for t in texts]
        word_lens = [len(t.split()) for t in texts]

        # Sample up to 200 images for quick dimension stats without full decoding overhead
        sample_n = min(len(ds), 200)
        widths, heights = [], []
        for idx in range(sample_n):
            img = ds[idx]["image"]
            w, h = img.size
            widths.append(w)
            heights.append(h)

        stats[split_name] = {
            "num_samples": len(ds),
            "avg_chars": float(np.mean(char_lens)) if char_lens else 0.0,
            "max_chars": int(np.max(char_lens)) if char_lens else 0,
            "avg_words": float(np.mean(word_lens)) if word_lens else 0.0,
            "max_words": int(np.max(word_lens)) if word_lens else 0,
            "avg_width_px": float(np.mean(widths)) if widths else 0.0,
            "avg_height_px": float(np.mean(heights)) if heights else 0.0,
            "min_width_px": int(np.min(widths)) if widths else 0,
            "max_width_px": int(np.max(widths)) if widths else 0,
        }
    return stats


def build_user_messages(prompt: str) -> List[Dict[str, Any]]:
    """Build the standardized Granite-Docling chat prompt for a single image."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def build_training_messages(prompt: str, transcription: str) -> List[Dict[str, Any]]:
    """Build full user + assistant conversation for supervised fine-tuning."""
    return build_user_messages(prompt) + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": transcription.strip()}],
        }
    ]


def find_subsequence_end(seq: Sequence[int], subseq: Sequence[int]) -> int:
    """Return index immediately after the last occurrence of subseq in seq, or -1."""
    n, m = len(seq), len(subseq)
    if m == 0 or m > n:
        return -1
    for start in range(n - m, -1, -1):
        if list(seq[start : start + m]) == list(subseq):
            return start + m
    return -1


class GraniteDoclingOCRCollator:
    """Data collator for supervised fine-tuning of Granite-Docling-258M.

    Key correctness guarantees:
    1. Masks all user prompt, image tokens, and assistant role header tokens with -100
       so cross-entropy loss is computed exclusively on the target transcription + EOS.
    2. Masks padding strictly via `attention_mask == 0` (NOT `labels == pad_token_id`),
       because Granite-Docling shares `pad_token_id == eos_token_id == 100257`.
    """

    def __init__(self, processor: Any, prompt: str) -> None:
        self.processor = processor
        self.prompt = prompt
        # Pre-compute the exact assistant turn header token IDs
        self.assistant_header_ids: List[int] = processor.tokenizer.encode(
            "<|start_of_role|>assistant<|end_of_role|>",
            add_special_tokens=False,
        )
        if not self.assistant_header_ids:
            raise ValueError("Failed to encode assistant header token sequence.")

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Right-padding is standard for causal LM training
        self.processor.tokenizer.padding_side = "right"

        texts: List[str] = []
        images: List[List[Image.Image]] = []
        for ex in examples:
            img = ex["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = img.convert("RGB")
            msgs = build_training_messages(self.prompt, str(ex["text"]))
            full_text = self.processor.apply_chat_template(
                msgs, add_generation_prompt=False
            )
            texts.append(full_text)
            images.append([img])

        batch = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = input_ids.clone()

        # 1. Mask padding tokens using attention_mask (preserves EOS token!)
        labels[attention_mask == 0] = -100

        # 2. Mask everything up to and including <|start_of_role|>assistant<|end_of_role|>
        for i in range(input_ids.size(0)):
            row_ids = input_ids[i].tolist()
            prompt_end = find_subsequence_end(row_ids, self.assistant_header_ids)
            if prompt_end == -1:
                raise ValueError(
                    "Assistant header sequence not found in tokenized training sample."
                )
            labels[i, :prompt_end] = -100

        batch["labels"] = labels
        return batch
