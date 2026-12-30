"""Execute the generated notebook end-to-end locally (tiny smoke configuration) to catch any cell error."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "granite_docling_handwritten_ocr.ipynb"
WORK_DIR = REPO_ROOT / "smoke_run"
OUT_PATH = WORK_DIR / "smoke_executed.ipynb"


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OCR_SMOKE_TEST"] = "1"
    nb = nbformat.read(NB_PATH, as_version=4)
    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(WORK_DIR)}},
        allow_errors=False,
    )
    t0 = time.time()
    try:
        client.execute()
        status = 0
        print(f"[SMOKE OK] All cells executed without errors in {time.time() - t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        status = 1
        print(f"[SMOKE FAILED] {type(exc).__name__}: {exc}")
    finally:
        nbformat.write(nb, OUT_PATH)

    # Print the text output of each executed code cell for inspection
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        texts = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                texts.append(out.get("text", ""))
            elif out.get("output_type") == "error":
                texts.append(f"ERROR {out.get('ename')}: {out.get('evalue')}")
        joined = "".join(texts).strip()
        if joined:
            print(f"--- cell {idx} ---\n{joined[-1200:]}")
    return status


if __name__ == "__main__":
    sys.exit(main())
