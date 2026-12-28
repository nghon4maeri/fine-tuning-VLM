"""CLI entrypoint to run Lab 2 experiments (E0-E4) and generate Table 2 + plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

# Allow running directly via `python scripts/run_experiments.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, seed_everything
from src.dataset import compute_dataset_statistics, load_ocr_splits
from src.model_factory import load_processor
from src.trainer import run_single_experiment
from src.visualization import (
    build_table2_dataframe,
    generate_quantitative_discussion_summary,
    plot_all_comparisons,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Lab 2: Fine-tuning Granite-Docling-258M for Handwritten OCR (E0-E4)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "experiment_config.yaml"),
        help="Path to experiment YAML configuration file.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["E0", "E1", "E2", "E3", "E4"],
        choices=["E0", "E1", "E2", "E3", "E4"],
        help="Subset of experiments to run.",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-plots", action="store_true", help="Skip matplotlib visualization rendering.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.max_train_samples is not None:
        cfg.dataset.train_samples = args.max_train_samples
    if args.max_val_samples is not None:
        cfg.dataset.val_samples = args.max_val_samples
    if args.max_eval_samples is not None:
        cfg.dataset.test_samples = args.max_eval_samples
    if args.epochs is not None:
        cfg.training.num_train_epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.per_device_train_batch_size = args.batch_size

    seed_everything(cfg.seed)

    print("Loading processor and Teklia/IAM-line dataset partitions...")
    processor = load_processor(cfg)
    splits = load_ocr_splits(cfg)
    stats = compute_dataset_statistics(splits)

    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Dataset statistics:", json.dumps(stats, indent=2))

    all_results: List[dict] = []
    for exp_id in args.experiments:
        res = run_single_experiment(exp_id, cfg, processor, splits)
        all_results.append(res)

    # Save combined Table 2 summary
    table2_df = build_table2_dataframe(all_results)
    table2_df.to_csv(results_dir / "table2_comparison.csv", index=False)
    with open(results_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 72)
    print("TABLE 2: COMPARISON OF EXPERIMENTAL RESULTS")
    print("=" * 72)
    print(table2_df.to_string(index=False))

    summary_md = generate_quantitative_discussion_summary(all_results)
    with open(results_dir / "discussion_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("\n" + summary_md)

    if not args.no_plots:
        plot_all_comparisons(
            all_results,
            save_dir=results_dir / "figures",
            min_full_ft_vram_gb=cfg.constraints.min_full_ft_vram_gb,
        )


if __name__ == "__main__":
    main()
