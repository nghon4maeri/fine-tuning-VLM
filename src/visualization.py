"""Table 2 formatting and publication-quality visualizations for Lab 2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_table2_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build Table 2 matching the exact column specification in Lab02.pdf."""
    rows = []
    for r in results:
        rows.append(
            {
                "Experiment": r["experiment_id"],
                "Configuration": r["name"],
                "Trainable Params": f"{r['trainable_params']:,}",
                "CER (%) ↓": round(r["cer_pct"], 2),
                "WER (%) ↓": round(r["wer_pct"], 2),
                "Exact Match (%) ↑": round(r["exact_match_pct"], 2),
                "Training Time (s) ↓": (
                    "N/A"
                    if r["training_time_sec"] is None
                    else round(r["training_time_sec"], 1)
                ),
                "GPU Memory (GB) ↓": (
                    "N/A"
                    if r["peak_gpu_memory_gb"] is None
                    else round(r["peak_gpu_memory_gb"], 2)
                ),
                "Inference Latency (ms/img) ↓": round(r["inference_latency_ms"], 1),
            }
        )
    return pd.DataFrame(rows)


def plot_all_comparisons(
    results: List[Dict[str, Any]],
    save_dir: str | Path | None = None,
    min_full_ft_vram_gb: float = 4.0,
) -> None:
    """Generate the full suite of Lab 2 comparison charts."""
    out_dir = Path(save_dir) if save_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    exps = [r["experiment_id"] for r in results]
    colors = ["#7f8c8d", "#2980b9", "#27ae60", "#e67e22", "#8e44ad"][: len(exps)]

    # 1. Accuracy Metrics (CER, WER, Exact Match)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    metrics_cfg = [
        ("cer_pct", "Character Error Rate (CER %, ↓)", axes[0]),
        ("wer_pct", "Word Error Rate (WER %, ↓)", axes[1]),
        ("exact_match_pct", "Exact Match Accuracy (%, ↑)", axes[2]),
    ]
    for key, title, ax in metrics_cfg:
        vals = [r[key] for r in results]
        bars = ax.bar(exps, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02 + 0.3,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    fig.suptitle(
        "Granite-Docling-258M Handwritten OCR — Recognition Accuracy Across E0–E4",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    if out_dir:
        fig.savefig(out_dir / "01_accuracy_comparison.png", dpi=180, bbox_inches="tight")
    plt.show()

    # 2. Training Efficiency (Training Time, Peak GPU Memory, Inference Latency)
    trained = [r for r in results if r["training_time_sec"] is not None]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    if trained:
        t_exps = [r["experiment_id"] for r in trained]
        t_colors = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad"][: len(t_exps)]

        times = [r["training_time_sec"] for r in trained]
        bars = axes[0].bar(t_exps, times, color=t_colors, edgecolor="black", linewidth=0.6)
        axes[0].set_title("Fine-Tuning Time (s, ↓)", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Seconds")
        for bar, v in zip(bars, times):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(times) * 0.02,
                f"{v:.1f}s",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        vrams = [r["peak_gpu_memory_gb"] for r in trained]
        bars = axes[1].bar(t_exps, vrams, color=t_colors, edgecolor="black", linewidth=0.6)
        axes[1].axhline(
            min_full_ft_vram_gb,
            color="crimson",
            linestyle="--",
            linewidth=1.3,
            label=f"Min E1 Req ({min_full_ft_vram_gb:.0f} GB)",
        )
        axes[1].set_title("Peak Training GPU Memory (GB, ↓)", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("VRAM (GB)")
        axes[1].legend(fontsize=8)
        for bar, v in zip(bars, vrams):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vrams) * 0.02,
                f"{v:.2f} GB",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    lats = [r["inference_latency_ms"] for r in results]
    bars = axes[2].bar(exps, lats, color=colors, edgecolor="black", linewidth=0.6)
    axes[2].set_title("Avg Inference Latency (ms/img, ↓)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Milliseconds / Image")
    for bar, v in zip(bars, lats):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(lats) * 0.02,
            f"{v:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Computational Efficiency — Training Time, Peak GPU VRAM & Inference Latency",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    if out_dir:
        fig.savefig(out_dir / "02_efficiency_comparison.png", dpi=180, bbox_inches="tight")
    plt.show()

    # 3. Accuracy vs Efficiency Trade-off Scatter (CER vs Peak VRAM & CER vs Latency)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if trained:
        for r, col in zip(trained, ["#2980b9", "#27ae60", "#e67e22", "#8e44ad"]):
            axes[0].scatter(
                r["peak_gpu_memory_gb"],
                r["cer_pct"],
                s=180,
                color=col,
                edgecolor="black",
                zorder=3,
                label=r["name"],
            )
            axes[0].annotate(
                r["experiment_id"],
                (r["peak_gpu_memory_gb"], r["cer_pct"]),
                textcoords="offset points",
                xytext=(8, 5),
                fontweight="bold",
            )
        axes[0].set_xlabel("Peak Training GPU Memory (GB) ↓")
        axes[0].set_ylabel("Test CER (%) ↓")
        axes[0].set_title("Accuracy vs. Training VRAM Trade-off", fontweight="bold")
        axes[0].legend(fontsize=8)

    for r, col in zip(results, colors):
        axes[1].scatter(
            r["inference_latency_ms"],
            r["cer_pct"],
            s=180,
            color=col,
            edgecolor="black",
            zorder=3,
            label=r["name"],
        )
        axes[1].annotate(
            r["experiment_id"],
            (r["inference_latency_ms"], r["cer_pct"]),
            textcoords="offset points",
            xytext=(8, 5),
            fontweight="bold",
        )
    axes[1].set_xlabel("Average Inference Latency (ms/image) ↓")
    axes[1].set_ylabel("Test CER (%) ↓")
    axes[1].set_title("Accuracy vs. Inference Latency Trade-off", fontweight="bold")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    if out_dir:
        fig.savefig(out_dir / "03_tradeoff_analysis.png", dpi=180, bbox_inches="tight")
    plt.show()

    # 4. Training Loss Convergence Curves across E1-E4
    if trained:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for r, col in zip(trained, ["#2980b9", "#27ae60", "#e67e22", "#8e44ad"]):
            hist = r.get("loss_history", [])
            steps = [h["step"] for h in hist if "loss" in h]
            losses = [h["loss"] for h in hist if "loss" in h]
            if steps:
                ax.plot(steps, losses, label=r["name"], color=col, linewidth=2.0)
        ax.set_xlabel("Optimization Step")
        ax.set_ylabel("Training Cross-Entropy Loss")
        ax.set_title("Training Loss Convergence (E1–E4)", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        if out_dir:
            fig.savefig(out_dir / "04_training_loss_curves.png", dpi=180, bbox_inches="tight")
        plt.show()


def generate_quantitative_discussion_summary(results: List[Dict[str, Any]]) -> str:
    """Compute exact quantitative deltas from results to support Section 5 Discussion."""
    by_id = {r["experiment_id"]: r for r in results}
    lines: List[str] = ["### Quantitative Summary for Discussion Questions\n"]

    if "E0" in by_id and "E1" in by_id:
        e0, e1 = by_id["E0"], by_id["E1"]
        cer_drop = e0["cer_pct"] - e1["cer_pct"]
        rel_cer = (cer_drop / e0["cer_pct"] * 100.0) if e0["cer_pct"] > 0 else 0.0
        lines.append(
            f"- **Q1 (Zero-shot vs Fine-tuning)**: Full fine-tuning (E1) reduces CER from "
            f"**{e0['cer_pct']:.2f}%** to **{e1['cer_pct']:.2f}%** ({cer_drop:+.2f} pp, "
            f"{rel_cer:.1f}% relative reduction) and raises Exact Match from "
            f"**{e0['exact_match_pct']:.2f}%** to **{e1['exact_match_pct']:.2f}%**."
        )

    if "E1" in by_id and "E2" in by_id:
        e1, e2 = by_id["E1"], by_id["E2"]
        cer_gap = e2["cer_pct"] - e1["cer_pct"]
        vram_save = (1.0 - e2["peak_gpu_memory_gb"] / e1["peak_gpu_memory_gb"]) * 100.0 if e1["peak_gpu_memory_gb"] else 0.0
        lines.append(
            f"- **Q2 (Partial vs Full FT)**: E2 achieves CER **{e2['cer_pct']:.2f}%** vs E1 **{e1['cer_pct']:.2f}%** "
            f"(Δ = {cer_gap:+.2f} pp) while saving **{vram_save:.1f}%** peak VRAM."
        )

    if "E1" in by_id and "E3" in by_id and "E4" in by_id:
        e1, e3, e4 = by_id["E1"], by_id["E3"], by_id["E4"]
        t_save_e3 = (1.0 - e3["training_time_sec"] / e1["training_time_sec"]) * 100.0
        t_save_e4 = (1.0 - e4["training_time_sec"] / e1["training_time_sec"]) * 100.0
        m_save_e3 = (1.0 - e3["peak_gpu_memory_gb"] / e1["peak_gpu_memory_gb"]) * 100.0
        m_save_e4 = (1.0 - e4["peak_gpu_memory_gb"] / e1["peak_gpu_memory_gb"]) * 100.0
        lines.append(
            f"- **Q3 (LoRA & QLoRA Savings vs E1)**: LoRA (E3) saves **{t_save_e3:.1f}%** time & **{m_save_e3:.1f}%** VRAM; "
            f"QLoRA (E4) saves **{t_save_e4:.1f}%** time & **{m_save_e4:.1f}%** VRAM."
        )

    if "E3" in by_id and "E4" in by_id:
        e3, e4 = by_id["E3"], by_id["E4"]
        cer_diff = e4["cer_pct"] - e3["cer_pct"]
        lat_diff = e4["inference_latency_ms"] - e3["inference_latency_ms"]
        lines.append(
            f"- **Q4 (Quantization Impact E4 vs E3)**: 4-bit NF4 changes CER by **{cer_diff:+.2f} pp** "
            f"({e3['cer_pct']:.2f}% → {e4['cer_pct']:.2f}%) and inference latency by **{lat_diff:+.1f} ms/img** "
            f"({e3['inference_latency_ms']:.1f} → {e4['inference_latency_ms']:.1f} ms/img)."
        )

    # Identify best accuracy and best trade-off
    trained_only = [r for r in results if r["experiment_id"] != "E0"]
    if trained_only:
        best_acc = min(trained_only, key=lambda x: x["cer_pct"])
        lines.append(
            f"- **Q5 (Best Trade-off)**: Lowest CER achieved by **{best_acc['name']}** ({best_acc['cer_pct']:.2f}%). "
            f"Compare CER against peak VRAM and latency in Table 2 & Figure 3 to justify the optimal trade-off."
        )

    return "\n".join(lines)
