"""Package the executed Lab 2 Jupyter Notebook into the required submission .zip file."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import nbformat


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Validate and zip the Lab 2 Jupyter Notebook (.ipynb) for submission."
    )
    parser.add_argument(
        "--notebook",
        type=str,
        default=str(repo_root / "notebooks" / "granite_docling_handwritten_ocr.ipynb"),
        help="Path to the .ipynb notebook to package.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(repo_root / "granite_docling_handwritten_ocr_submission.zip"),
        help="Destination zip file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nb_path = Path(args.notebook).resolve()
    out_path = Path(args.output).resolve()

    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")
    if nb_path.suffix != ".ipynb":
        raise ValueError(f"Expected a .ipynb file, got: {nb_path.name}")

    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    executed_cells = [c for c in code_cells if c.get("execution_count") is not None]

    print(f"Validated notebook: {nb_path.name}")
    print(f"  Total cells: {len(nb.cells)} (Code: {len(code_cells)}, Executed: {len(executed_cells)})")
    if len(executed_cells) == 0:
        print(
            "  [NOTE] Notebook has no recorded cell outputs yet. Make sure to run all cells "
            "on Google Colab (T4 GPU) before final submission!"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(nb_path, arcname=nb_path.name)

    print(f"Created submission archive: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
