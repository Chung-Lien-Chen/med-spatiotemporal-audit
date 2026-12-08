# MedFrame-Audit: Spatiotemporal Cue Removal & Cross-Frame Redundancy Auditing

A deterministic, reproducible PyTorch/Python research benchmark implementing **Progressive Spatiotemporal Cue Removal** and **Training-Free Cross-Frame Redundancy Analysis** on multi-frame clinical sequences (`SuhaoYu1020/MedFrameQA`, CC-BY-4.0).

> **Project Selection & 3-Prospect Comparison:**
> - [docs/project_selection_audit.md](docs/project_selection_audit.md): Verification of Prof. Shao-Yuan Lo's 2025–2027 TRAI Lab trajectory, scoop audit (*MIRAGE* on `MedXpertQA-MM`), 7-dataset comparison matrix, and hypotheses H1–H4.
> - [docs/three_prospects_comparison.md](docs/three_prospects_comparison.md): Real NVIDIA L4 empirical comparison across 3 prospects (`Qwen2.5-VL-3B` & `7B`, `0%` parse failures) and final pitch selection.
>
> **Verified Real Empirical Highlights (`MedFrameQA`, NVIDIA L4):**
> - **Dataset Forensics (`N=2,851`):** `539` unique `video_id`s (max `131` Qs/video); blind `longest_option` scores `40.2%` vs. `16.7%` chance ($p = 2.11\times 10^{-195}$).
> - **Zero-Truncation Choice Logits (`N=200`, `3B` / `7B`):** `full_ordered = 44.5% / 43.0%`, `text_only = 40.5% / 38.5%`, `single_frame = 43.0% / 44.0%`, **True Multi-Frame Synthesis = `6.0% / 5.5%`**, **Order Blindness (Explicit) = `86.5% / 87.6%`**, **Last-Frame Contradiction Blindness = `83.5% / 72.0%`**.
> - **DRAMA-Med Pruning:** `drama_pruned` cuts `19.2%` visual tokens (`1.19×–1.24×` speedup) with `+0.5%` to `+1.0%` accuracy (`45.0% / 44.0%`).

## Diagnostic Protocol (6 Paired Conditions)

Every item is deduplicated to **1 item per unique `video_id`** to prevent within-video clustering leakage, then evaluated across 6 paired conditions:

1. **`full_ordered`**: Original ordered clinical frame sequence $(I_1, \dots, I_K)$ + clinical question + 6 choices (`A`–`F`).
2. **`text_only`**: Clinical question + choices with all frames removed (`mask_mode: omit` or resolution-matched `gray_placeholder`). Isolates pure text-prior shortcuts.
3. **`single_frame`**: Only a single frame ($I_{\lfloor K/2 \rfloor}$) + question + choices. Isolates **static snapshot shortcuts**.
4. **`shuffled_order`**: Strict non-identity **derangement** ($\pi(i) \neq i\ \forall i$) of the frame sequence. Quantifies **Order Blindness**, stratified by `order_explicit` vs. `order_implicit` questions.
5. **`frame_mismatched`**: Preserves $(I_1, \dots, I_{K-1})$ intact and replaces **only the final frame $I_K$** with a scan from a different body `system` and `video_id`. Quantifies **Partial-Sequence Contradiction Blindness**.
6. **`diff_augmented`**: Original sequence $(I_1, \dots, I_K)$ augmented with a training-free **Frame-Difference Salience Map** highlighting cross-frame clinical changes.

## Repository Structure

```text
med-spatiotemporal-audit/
├── README.md
├── requirements.txt
├── configs/
│   └── pilot_config.yaml
├── docs/
│   └── project_selection_audit.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Video-ID deduplication, stratified sampling, SHA-256 manifest
│   ├── forensics.py         # Zero-mock video_id clustering & option-length shortcut audit
│   ├── visual_dynamics.py   # Inter-frame redundancy (R_seq), change energy, diff-map overlay
│   ├── perturbations.py     # 6 spatiotemporal cue-removal & augmentation conditions
│   ├── model_runner.py      # HuggingFace Qwen2.5-VL + --mock mode + JSONL checkpointing
│   ├── parser.py            # Strict answer extraction + parse-failure logging
│   ├── metrics.py           # 3-way decomposition, McNemar's tests, Spearman R_seq, RL split export
│   └── visualize.py         # 4 publication-grade 300 DPI figures (PNG+PDF) + summary_report.md
├── scripts/
│   ├── 00_dataset_audit.py  # Zero-mock dataset forensics (clustering, length bias, dynamics)
│   ├── 01_prepare_data.py
│   ├── 02_run_eval.py
│   └── 03_analyze_and_plot.py
├── notebooks/
│   └── run_medframe_audit_colab_t4.ipynb
└── tests/
    └── test_pipeline.py
```

## Google Colab T4 (1-Click Real Model Run)

Open [notebooks/run_medframe_audit_colab_t4.ipynb](notebooks/run_medframe_audit_colab_t4.ipynb) in Google Colab with a free **T4 GPU (15 GB VRAM)** to run `Qwen/Qwen2.5-VL-3B-Instruct` in 4-bit (`--load-in-4bit --dtype float16 --max-new-tokens 256`).
- Set `LIMIT = 50` for a ~5-minute sanity check, or `LIMIT = 0` for the full `N = 200` × 6 conditions pilot (~15–25 minutes) with automatic checkpoint-resume and inline 300 DPI plots.

## Setup

```bash
pip install -r requirements.txt
```

Core dependencies (`numpy`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, `seaborn`, `Pillow`, `PyYAML`, `pytest`, `tqdm`) run all CPU steps including `--mock` end-to-end. GPU inference requires `torch`, `transformers>=4.49.0`, `accelerate`, `bitsandbytes`, and `qwen-vl-utils`.

## 3-Step Pipeline Execution

Run all commands from inside `med-spatiotemporal-audit/`:

### 1. Prepare Dataset & Compute Visual Dynamics
```bash
python scripts/01_prepare_data.py --config configs/pilot_config.yaml
python scripts/00_dataset_audit.py --config configs/pilot_config.yaml  # Optional: zero-mock forensics
```
Caches `SuhaoYu1020/MedFrameQA` metadata, deduplicates by `video_id`, draws a deterministic stratified sample (`N=200`, `seed=42`) balanced across `system × modality`, downloads genuine frame JPEGs once to `data/raw/images/`, computes real inter-frame redundancy & change energy, and writes `data/processed/pilot_manifest.jsonl` + `pilot_manifest.sha256`.

> **Zero-Mock Dataset Forensics Already Verified (`scripts/00_dataset_audit.py`):**
> - **Hidden `video_id` Clustering:** All `2,851` test questions originate from only `539` unique videos (`94.1%` in multi-question videos, up to `131` questions per video) — validating our strict 1-question-per-`video_id` deduplication.
> - **Zero-Vision Option-Length Shortcut:** Picking the longest option blindly achieves **`40.2%`** accuracy across `N=2,851` vs. `16.7%` 6-way chance ($p = 2.11\times 10^{-195}$).
> - Outputs: `results/metrics/dataset_forensics_real.json` & `results/figures/fig0_real_dataset_forensics.{png,pdf}`.

### 2. Run Checkpointed Evaluation
```bash
# Deterministic CPU dry-run:
python scripts/02_run_eval.py --config configs/pilot_config.yaml --mock

# Real open-weight MLLM inference (GPU / Colab T4 with 4-bit quantization):
python scripts/02_run_eval.py --config configs/pilot_config.yaml --model Qwen/Qwen2.5-VL-3B-Instruct --load-in-4bit
```

### 3. Analyze, Export RL Splits & Plot
```bash
# Mock analysis:
python scripts/03_analyze_and_plot.py --config configs/pilot_config.yaml --mock

# Real model analysis:
python scripts/03_analyze_and_plot.py --config configs/pilot_config.yaml --model Qwen/Qwen2.5-VL-3B-Instruct
```
Outputs:
- `results/metrics/summary_metrics.json`
- `data/processed/rl_shortcut_hardened_splits.json` (`video_id`-grouped train/val/test split)
- `results/figures/fig1_spatiotemporal_cue_ladder.{png,pdf}`
- `results/figures/fig2_multiframe_shortcut_decomposition.{png,pdf}`
- `results/figures/fig3_modality_system_heatmap.{png,pdf}`
- `results/figures/fig4_redundancy_dynamics_audit.{png,pdf}`
- `results/summary_report.md`

## Tests

```bash
pytest -v tests/test_pipeline.py
```
