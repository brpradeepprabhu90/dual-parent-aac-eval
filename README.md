# Dual-Parent Pediatric AAC Voice Synthesis — Reproducible Evaluation Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23580463.svg)](https://doi.org/10.5281/zenodo.24941894)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Standalone evaluation benchmark for controllable dual-parent speaker embedding interpolation and developmental pediatric acoustic adaptation (ages 3–18) in Augmentative and Alternative Communication (AAC).

## Overview

This repository provides the reproducible evaluation pipeline comparing three acoustic synthesis configurations across multiple adult male–female speaker pairs, developmental ages, genders, and blend ratios (alpha in [0, 1]):

1. **Baseline A (Linear + librosa):** Naive linear speaker embedding averaging with phase-vocoder pitch shifting (no vocal-tract formant scaling).
2. **Baseline B (Norm-Pres. + librosa):** Norm-preserving speaker embedding interpolation with phase-vocoder pitch shifting.
3. **Proposed (Norm-Pres. + Praat PSOLA):** Norm-preserving speaker embedding interpolation with Praat Pitch-Synchronous Overlap-Add (PSOLA) target-F0 and vocal-tract formant shifting.

Objective evaluation metrics:

- **Intelligibility (WER %):** Automated transcription via Faster-Whisper (`large-v3`) scored with `jiwer`.
- **Pitch Accuracy (ΔF0 in Hz):** Absolute error between measured output median F0 (via Praat `To Pitch`) and the developmental age/gender target F0.
- **Parental Speaker Similarity (Sim_M, Sim_F):** Cosine similarity of SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`) embeddings against maternal and paternal reference clips.
- **Inference Speed (RTF):** Real-Time Factor measured end-to-end on GPU.

## Repository Structure

```text
dual-parent-aac-eval/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── phrases.txt                  # 20 balanced pediatric AAC utterances
│   └── pairs/
│       ├── pairs_manifest.csv       # Reproducible LibriSpeech speaker IDs
│       └── pair_01/                 # Ignored by Git (generated locally)
│           ├── mother.wav
│           └── father.wav
├── src/
│   ├── __init__.py
│   ├── prepare_pairs.py             # Downloads & builds public LibriSpeech pairs
│   ├── acoustics.py                 # Blending (linear vs. norm) & shifting (librosa vs. Praat)
│   ├── metrics.py                   # Whisper WER, ECAPA-TDNN similarity, Praat F0
│   └── run_ablation.py              # 3-way benchmark runner -> CSVs + LaTeX table
└── results/
    ├── ablation_summary.csv         # Aggregated metrics by configuration
    ├── table_latex.tex              # Publication-ready LaTeX table
    └── audio/                       # Ignored by Git (generated locally)
```

## 1. Environment Setup (Python 3.10 + NVIDIA GPU)

Create and activate a Python 3.10 virtual environment using `uv`:

```powershell
uv venv .venv --python 3.10
.\.venv\Scripts\Activate.ps1
```

Install dependencies in two steps. Because `chatterbox-tts` pins `torchaudio==2.6.0` on PyPI and `resemble-perth` requires `pkg_resources` (`setuptools<81`), install base packages from PyPI first, then swap `torch` and `torchaudio` to CUDA 12.8 (`cu128`) for NVIDIA RTX 50-series / Blackwell (`sm_120`) GPUs (adjust the index URL if using an older CUDA driver):

```powershell
# Step 1: Install base dependencies cleanly from PyPI
uv pip install -r requirements.txt

# Step 2: Swap PyTorch & torchaudio to CUDA 12.8 (cu128)
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps
```

Verify the environment before running:

```powershell
python -c "import torch, perth; from chatterbox.tts import ChatterboxTTS; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Watermarker:', perth.PerthImplicitWatermarker is not None)"
```

## 2. Prepare Public Speaker Pairs (LibriSpeech `test-clean`)

Generate 5 reproducible male–female speaker pairs (8–14 seconds per speaker) from the LibriSpeech `test-clean` corpus (CC BY 4.0). This script downloads the archive temporarily, writes `mother.wav` and `father.wav` for `pair_01` through `pair_05`, records exact speaker IDs in `data/pairs/pairs_manifest.csv`, and cleans up the raw archive:

```powershell
python src/prepare_pairs.py --num-pairs 5
```

## 3. Run the 3-Way Objective Ablation

Quick smoke test (1 age, 2 phrases):

```powershell
python src/run_ablation.py --ages 6 --genders boy --alphas 0.0 0.5 1.0 --max-phrases 2
```

Full 3,000-sample benchmark (5 pairs × 4 ages × 2 genders × 5 blend ratios × 5 phrases × 3 configurations):

```powershell
python src/run_ablation.py --ages 4 7 11 14 --genders boy girl --alphas 0.0 0.25 0.5 0.75 1.0 --max-phrases 5
```

Outputs are written to:

- `results/ablation_raw.csv` (per-utterance logs)
- `results/ablation_summary.csv` (aggregated summary by configuration)
- `results/table_latex.tex` (LaTeX table formatted for publication)

## 4. Benchmark Summary (3,000 Samples, NVIDIA RTX 5070)

| Configuration | WER (%) ↓ | ΔF₀ (Hz) ↓ | Sim_M (α=0.5) | Sim_F (α=0.5) | RTF ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline A (Linear + librosa) | 0.92 | 13.4 | 0.159 | 0.020 | 1.76 |
| Baseline B (Norm-Pres. + librosa) | 1.26 | 12.9 | 0.161 | 0.020 | 1.97 |
| **Proposed (Norm-Pres. + Praat PSOLA)** | **0.45** | **2.6** | **0.332** | **0.056** | **1.79** |

Key findings:

- **Intelligibility:** Praat PSOLA reduces Word Error Rate to **0.45%** (less than half of Baseline A and nearly one-third of Baseline B).
- **Pitch Accuracy:** Targeting absolute developmental F0 reduces median pitch error from **12.9–13.4 Hz** down to **2.6 Hz**.
- **Speaker Similarity:** Preserving formant structure more than doubles maternal cosine similarity (**0.332** vs. **0.159–0.161**) and improves paternal similarity (**0.056** vs. **0.020**) at α = 0.5.
- **Compute Cost:** Acoustic gains are achieved at comparable inference speed (**1.79 RTF** vs. **1.76–1.97 RTF**).

## 5. Privacy, Data, and Licensing

- **Repository License:** All original evaluation code and scripts in this repository are released under the **MIT License** (see `LICENSE`).
- **No Private Audio Committed:** `.gitignore` excludes `data/pairs/**/*.wav`, `data/_librispeech_tmp/`, `results/audio/`, and model checkpoints. Only `data/pairs/pairs_manifest.csv` and aggregated CSV/LaTeX results are tracked.
- **Third-Party Dependencies:** Installed separately via `requirements.txt` under their respective licenses—Chatterbox TTS (MIT License, with PerTh perceptual neural watermarking), Praat/Parselmouth (GPLv3), and LibriSpeech `test-clean` (CC BY 4.0).

## 6. Citation

If you use this benchmark or code in your research, please cite the accompanying preprint:

```bibtex
@misc{bellikothramesh2026dualparentaac,
  author       = {Bellikoth Ramesh, Pradeep Prabhu},
  title        = {Controllable Dual-Parent Voice Synthesis and Developmental Pediatric Acoustic Adaptation for Augmentative and Alternative Communication},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24941894},
  url          = {https://doi.org/10.5281/zenodo.24941894}
}
```
