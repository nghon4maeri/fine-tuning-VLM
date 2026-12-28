# Lab 2 — Fine-Tuning `Granite-Docling-258M` for Handwritten OCR

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Model](https://img.shields.io/badge/Model-ibm--granite%2Fgranite--docling--258M-purple)
![Dataset](https://img.shields.io/badge/Dataset-Teklia%2FIAM--line-green)
![Hardware](https://img.shields.io/badge/Target%20GPU-NVIDIA%20T4%20(16%20GB)-orange)

A complete, reproducible repository and self-contained Google Colab submission notebook for **Lab 2: Fine-tuning a Vision-Language Model for Handwritten OCR** (`CSC15006` — Introduction to Natural Language Processing).

---

## 1. Objective

Fine-tune the lightweight Vision-Language Model **`ibm-granite/granite-docling-258M`** (~258M parameters, Idefics3 architecture with SigLIP2 vision encoder, pixel-shuffle connector, and Granite-165M LLM decoder) on handwritten text recognition, and systematically compare **five fine-tuning configurations** across:

- **Recognition accuracy**: Character Error Rate (CER ↓), Word Error Rate (WER ↓), Exact Match Accuracy (↑)
- **Training efficiency**: Fine-tuning wall-clock time (s ↓), Peak GPU VRAM consumption during training (GB ↓)
- **Inference efficiency**: Average inference latency (ms/image ↓)

---

## 2. Dataset (`Teklia/IAM-line`)

| Property | Details |
| :--- | :--- |
| **Source** | [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) (derived from the IAM Handwriting Database, Marti & Bunke, 2002) |
| **Language** | English |
| **Full Size** | 6,482 train / 976 validation / 2,915 test (10,373 handwritten text-line images) |
| **Lab Subset (default)** | 1,200 train / 200 validation / 300 test (fixed seed `42`, configurable in `configs/experiment_config.yaml`) |
| **Annotation Format** | Line-level RGB images (fixed height 128 px, preserved aspect ratio) paired with UTF-8 ground-truth text transcriptions |

---

## 3. Experimental Configurations (Table 1)

All five configurations share the exact same pretrained checkpoint (`ibm-granite/granite-docling-258M`), dataset partitions, image preprocessing (`longest_edge=1024`, tile splitting enabled), chat prompt template, postprocessing, and greedy decoding settings (`max_new_tokens=96`, `do_sample=False`).

| Experiment | Vision Encoder (`vision_model`, 86.4M) | Connector (`connector`, 7.1M) | LLM (`text_model`, 164.0M) |
| :--- | :---: | :---: | :---: |
| **E0 – Zero-shot** | Frozen | Frozen | Frozen |
| **E1 – Full fine-tuning** | Trainable | Trainable | Trainable |
| **E2 – Partial fine-tuning** | Frozen | Trainable | Trainable |
| **E3 – LoRA** | Frozen | Frozen | LoRA (`r=16, alpha=32`, LLM linear layers only) |
| **E4 – QLoRA** | Frozen | Frozen | 4-bit NF4 + LoRA (`vision_model`, `connector`, `lm_head` skipped from quantization) |

### Critical Technical Safeguards Built Into This Repo

1. **Strict Component Isolation for LoRA/QLoRA**: Both `vision_model` and `text_model` contain `q_proj`, `k_proj`, and `v_proj` layers. Using naive module-name lists would accidentally attach LoRA to the frozen vision encoder. This repo uses an explicit regex targeting `text_model.layers.\d+...` ONLY and runs an automated parameter audit after model construction to assert zero trainable parameters in frozen components.
2. **T4 Numerical Stability & >4 GB VRAM Guarantee**: NVIDIA T4 GPUs lack native `bfloat16`, and `granite-docling-258M` is known to suffer FP16 overflow (emitting repeating `!!!!!!!` tokens) on T4. Training E1–E3 in `float32` (and E4 with NF4 4-bit + `float16`/`float32` compute) ensures numerical stability on T4 while keeping E1 full fine-tuning peak VRAM reliably above the required **4 GB** threshold and safely within **16 GB**.
3. **EOS-Safe Label Masking**: In `granite-docling-258M`, `pad_token_id == eos_token_id == 100257`. Masking labels by `labels == pad_token_id` would destroy the assistant's EOS stop token. Our data collator masks padding strictly via `attention_mask == 0` and masks prompt/image tokens via exact prompt-length boundaries.
4. **Fair DocTags Postprocessing**: Zero-shot `granite-docling-258M` emits structural `<doctag><text><loc_...>` markup. An identical deterministic `clean_ocr_output()` function is applied to predictions from all five experiments (E0–E4) so zero-shot OCR accuracy is evaluated fairly on transcription quality.

---

## 4. Repository Structure

```text
Lab2/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── experiment_config.yaml        # Central configuration for dataset, model, E0–E4 & evaluation
├── notebooks/
│   └── Lab2_Granite_Docling_Handwritten_OCR.ipynb  # Self-contained Colab T4 submission notebook
├── src/
│   ├── __init__.py
│   ├── config.py                     # YAML config loader and typed dataclasses
│   ├── dataset.py                    # Teklia/IAM-line loader, deterministic splits, EDA & VLM collator
│   ├── model_factory.py              # Builders for E0–E4 + automated parameter-freezing audit
│   ├── metrics.py                    # CER, WER, Exact Match, DocTags cleaner, latency benchmark
│   ├── trainer.py                    # Unified training/eval loop with isolated peak VRAM tracking
│   └── visualization.py              # Table 2 renderer + matplotlib comparison & trade-off plots
├── scripts/
│   ├── run_experiments.py            # CLI entrypoint to run all or selected experiments (E0–E4)
│   ├── build_notebook.py             # Generates/syncs the self-contained submission notebook
│   └── package_submission.py         # Packages the executed notebook into submission .zip
├── tests/
│   └── test_pipeline.py              # Unit tests for freezing masks, LoRA isolation, collator & metrics
└── results/
    └── .gitkeep
```

---

## 5. Quick Start

### Option A — Google Colab (NVIDIA T4 16 GB, Recommended for Submission)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/Lab2_Granite_Docling_Handwritten_OCR.ipynb`.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** (estimated total runtime for E0–E4 on 1,200/200/300 subset: ~25–40 minutes on T4).
4. Inspect the generated **Table 2**, comparison charts, and data-driven discussion summary, then download the executed `.ipynb` and zip it for submission (or run `python scripts/package_submission.py --notebook path/to/executed.ipynb`).

### Option B — Local CLI Execution

```bash
pip install -r requirements.txt

# Run all 5 experiments (E0..E4)
python scripts/run_experiments.py --config configs/experiment_config.yaml

# Or run specific experiments / quick smoke test
python scripts/run_experiments.py --experiments E0 E3 --max-train-samples 64 --max-eval-samples 32 --epochs 1
```

### Running Unit Tests

```bash
pytest -v tests/test_pipeline.py
```

### Packaging the Submission Zip

```bash
python scripts/package_submission.py --notebook notebooks/Lab2_Granite_Docling_Handwritten_OCR.ipynb --output Lab2_Submission.zip
```
