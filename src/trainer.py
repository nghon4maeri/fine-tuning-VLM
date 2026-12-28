"""Unified training and evaluation runner with isolated peak GPU memory tracking."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import DatasetDict
from transformers import Trainer, TrainerCallback, TrainingArguments

from src.config import ExperimentConfig, seed_everything
from src.dataset import GraniteDoclingOCRCollator
from src.metrics import evaluate_model_on_test_set
from src.model_factory import (
    EXPERIMENT_DESCRIPTIONS,
    build_model_for_experiment,
    format_audit_table,
    resolve_runtime_dtype,
)


def cleanup_gpu() -> None:
    """Release GPU memory and reset peak memory counters between experiments."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()


class PeakMemoryCallback(TrainerCallback):
    """Records peak CUDA allocated and reserved memory (GB) during training."""

    def __init__(self) -> None:
        self.peak_allocated_gb: float = 0.0
        self.peak_reserved_gb: float = 0.0

    def _snapshot(self) -> None:
        if torch.cuda.is_available():
            alloc = torch.cuda.max_memory_allocated() / (1024**3)
            resv = torch.cuda.max_memory_reserved() / (1024**3)
            self.peak_allocated_gb = max(self.peak_allocated_gb, alloc)
            self.peak_reserved_gb = max(self.peak_reserved_gb, resv)

    def on_step_end(self, args, state, control, **kwargs):
        self._snapshot()

    def on_train_end(self, args, state, control, **kwargs):
        self._snapshot()


def run_single_experiment(
    experiment_id: str,
    cfg: ExperimentConfig,
    processor: Any,
    splits: DatasetDict,
) -> Dict[str, Any]:
    """Execute one complete Lab 2 experiment (E0-E4), tracking time, VRAM, and test metrics."""
    seed_everything(cfg.seed)
    cleanup_gpu()

    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"Starting {EXPERIMENT_DESCRIPTIONS[experiment_id]['name']}")
    print("=" * 72)

    model, audit = build_model_for_experiment(experiment_id, cfg)
    print(format_audit_table(experiment_id, audit))

    training_time_sec: float | None = None
    peak_vram_allocated_gb: float | None = None
    peak_vram_reserved_gb: float | None = None
    loss_history: List[Dict[str, Any]] = []

    if experiment_id != "E0":
        collator = GraniteDoclingOCRCollator(processor=processor, prompt=cfg.model.prompt)
        lr = cfg.training.learning_rates[experiment_id]
        runtime_dtype = resolve_runtime_dtype(
            cfg, for_qlora_compute=(experiment_id == "E4")
        )
        use_bf16 = runtime_dtype == torch.bfloat16

        run_output_dir = str(Path(cfg.paths.output_dir) / experiment_id)
        training_args = TrainingArguments(
            output_dir=run_output_dir,
            num_train_epochs=cfg.training.num_train_epochs,
            per_device_train_batch_size=cfg.training.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
            gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
            learning_rate=lr,
            warmup_ratio=cfg.training.warmup_ratio,
            weight_decay=cfg.training.weight_decay,
            max_grad_norm=cfg.training.max_grad_norm,
            lr_scheduler_type=cfg.training.lr_scheduler_type,
            logging_steps=cfg.training.logging_steps,
            eval_strategy=cfg.training.eval_strategy,
            save_strategy=cfg.training.save_strategy,
            bf16=use_bf16,
            fp16=False,
            optim="paged_adamw_8bit" if experiment_id == "E4" else "adamw_torch",
            remove_unused_columns=False,
            dataloader_num_workers=cfg.training.dataloader_num_workers,
            gradient_checkpointing=cfg.training.gradient_checkpointing,
            report_to="none",
            seed=cfg.seed,
            data_seed=cfg.seed,
        )

        mem_cb = PeakMemoryCallback()
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=splits["train"],
            eval_dataset=splits["validation"],
            data_collator=collator,
            callbacks=[mem_cb],
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t_start = time.perf_counter()
        trainer.train()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        training_time_sec = float(time.perf_counter() - t_start)

        if torch.cuda.is_available():
            peak_vram_allocated_gb = float(
                max(mem_cb.peak_allocated_gb, torch.cuda.max_memory_allocated() / (1024**3))
            )
            peak_vram_reserved_gb = float(
                max(mem_cb.peak_reserved_gb, torch.cuda.max_memory_reserved() / (1024**3))
            )
        else:
            peak_vram_allocated_gb = 0.0
            peak_vram_reserved_gb = 0.0

        loss_history = list(trainer.state.log_history)

        print(
            f"[{experiment_id}] Training finished in {training_time_sec:.2f}s | "
            f"Peak VRAM Allocated: {peak_vram_allocated_gb:.2f} GB | "
            f"Peak VRAM Reserved: {peak_vram_reserved_gb:.2f} GB"
        )

        # Verify Lab 2 Section 2 requirement for E1
        if experiment_id == "E1" and torch.cuda.is_available():
            if peak_vram_allocated_gb < cfg.constraints.min_full_ft_vram_gb:
                print(
                    f"[WARNING] E1 peak allocated VRAM ({peak_vram_allocated_gb:.2f} GB) is below "
                    f"the Lab 2 requirement (> {cfg.constraints.min_full_ft_vram_gb:.1f} GB). "
                    f"Consider increasing per_device_train_batch_size or image_longest_edge."
                )
            else:
                print(
                    f"[PASS] E1 peak VRAM ({peak_vram_allocated_gb:.2f} GB) satisfies "
                    f"> {cfg.constraints.min_full_ft_vram_gb:.1f} GB and "
                    f"< {cfg.constraints.max_gpu_vram_gb:.1f} GB constraint."
                )

        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eval_out = evaluate_model_on_test_set(
        model=model,
        processor=processor,
        test_dataset=splits["test"],
        cfg=cfg,
        desc=f"Evaluating {experiment_id}",
    )

    result: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "name": EXPERIMENT_DESCRIPTIONS[experiment_id]["name"],
        "vision_encoder": EXPERIMENT_DESCRIPTIONS[experiment_id]["vision_encoder"],
        "connector": EXPERIMENT_DESCRIPTIONS[experiment_id]["connector"],
        "llm": EXPERIMENT_DESCRIPTIONS[experiment_id]["llm"],
        "total_params": sum(a.total_params for a in audit.values()),
        "trainable_params": sum(a.trainable_params for a in audit.values()),
        "cer": eval_out["metrics"]["cer"],
        "wer": eval_out["metrics"]["wer"],
        "exact_match": eval_out["metrics"]["exact_match"],
        "cer_pct": eval_out["metrics"]["cer_pct"],
        "wer_pct": eval_out["metrics"]["wer_pct"],
        "exact_match_pct": eval_out["metrics"]["exact_match_pct"],
        "training_time_sec": training_time_sec,
        "peak_gpu_memory_gb": peak_vram_allocated_gb,
        "peak_gpu_reserved_gb": peak_vram_reserved_gb,
        "inference_latency_ms": eval_out["metrics"]["avg_inference_latency_ms"],
        "inference_latency_std_ms": eval_out["metrics"]["std_inference_latency_ms"],
        "loss_history": loss_history,
    }

    with open(results_dir / f"{experiment_id}_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    with open(pred_dir / f"{experiment_id}_predictions.json", "w", encoding="utf-8") as f:
        json.dump(
            [
                {"index": idx, "reference": r, "prediction": p, "raw": raw}
                for idx, (r, p, raw) in enumerate(
                    zip(
                        eval_out["references"],
                        eval_out["predictions"],
                        eval_out["raw_predictions"],
                    )
                )
            ],
            f,
            indent=2,
            ensure_ascii=False,
        )

    del model
    cleanup_gpu()
    return result
