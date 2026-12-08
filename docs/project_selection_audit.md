# Project Selection, Scoop Audit & Experimental Design

**Target Lab:** Prof. Shao-Yuan Lo (羅紹元), Trustworthy Artificial Intelligence Lab (TRAI Lab), NTU CSIE  
**Candidate Profile:** 5th-year NTU Medical Student (Neurobiology Program) — Offline RL credibility auditing (`MIMIC-IV`), naturalistic fMRI (subjective fear / trait anxiety, *NeuroImage* revision), clinical/PM&R research (MSK ultrasound, TBI/ICH recovery).  
**Outcome:** Pivot from static `MedXpertQA-MM` (already scooped by Stanford's *MIRAGE*, March 2026) to **`MedFrame-Audit`**: *Progressive Spatiotemporal Cue Removal & Cross-Frame Visual Redundancy Auditing on Multi-Frame Clinical Sequences (`SuhaoYu1020/MedFrameQA`)*.

---

## 1. Phase 1 — Independent Verification of Prof. Shao-Yuan Lo's 2025–2027 Portfolio

Independent literature verification (`shaoyuanlo.github.io`, NeurIPS/ICML/CVPR/IJCV/SLT/WACV/arXiv) confirms Prof. Lo's research centers on **Trustworthy Multimodal Reasoning** with a distinctive **3-stage scientific loop**:

1. **Diagnostic Cue-Removal Benchmarks (Exposing Hidden Shortcuts):**
   - *When Demonstrations Fail: Diagnosing the Limits of In-Context Learning in Large Audio-Language Models with Progressive Cue Removal* (Piao et al., **IEEE SLT 2026**) & *AudioICL-Bench*: Progressively strips semantic and perceptual cues to separate superficial formatting compliance from genuine cross-modal task learning.
   - *From Shortcuts to Reasoning: Robust Post-Training of Theory of Mind with Reinforcement Learning* (Zhong et al., **arXiv:2606.09092**, June 2026): Demonstrates that apparent high scores on reasoning benchmarks inflate true capability due to spurious correlations, then fixes them via **Thinking-RFT** (verifiable-reward RL post-training).
2. **Training-Free Spatiotemporal & Redundancy Mechanistic Analysis:**
   - *DRAMA: Dissecting Attention Redundancy for Accelerating Multimodal Diffusion Large Language Models* (Hung et al., **NeurIPS 2026**): Training-free spatial and temporal redundancy dissection (SVTP + SGAS) yielding up to 18× acceleration without retraining.
   - *MUSTARD: Spatiotemporal Dynamics-Aware Industrial Anomaly Detection and Reasoning* (Chen et al., **WACV 2027**): Exposes how MLLMs rely on static appearance cues and fail on dynamics-based anomalies; introduces training-free optical-flow/difference-augmented reasoning.
   - *StimuVAR* (**IJCV 2025**) & *ProSGNeRF* (**IJCV 2026**): Spatiotemporal stimuli-aware affective video reasoning and dynamic 3D scene graphs.
3. **Medical Imaging & Social/Cognitive Foundations:**
   - *SPIE Medical Imaging 2024* (**Robert F. Wagner Best Student Paper Award**), *SPIE 2025* test-time training for medical imaging, *IEEE Transactions on Medical Imaging* (CBCT DDPM reconstruction), *Anomaly-OV* (**CVPR 2025**), and *Scalable Bayesian Theory-of-Mind Planner* (**ICML 2025 Spotlight**).

**Key Takeaway:** Prof. Lo's lab does *not* build generic clinical GPT wrappers. It values **controlled ablation ladders that isolate shortcuts**, **training-free spatiotemporal/redundancy mechanisms**, and **verifiable RL post-training datasets**—all anchored in rigorous statistical auditing.

---

## 2. Phase 1 — Scoop & Novelty Audit (2025–2026 Literature)

| Initial / Candidate Direction | Literature Status (2025–2026) | Novelty Verdict |
| :--- | :--- | :--- |
| **Static blind / text-only audit on `MedXpertQA-MM`** | **Scooped.** *MIRAGE: The Illusion of Visual Understanding* (Asadi, Li Fei-Fei, Adeli, Ashley et al., **arXiv:2603.21687**, March 2026) already evaluated frontier VLMs on `MedXpertQA-MM` with images removed, documented "mirage reasoning", and proposed `B-Clean` filtering. | **Low novelty** as a standalone pitch. |
| **Pretraining contamination audit on `OmniMedVQA`** | **Scooped.** *Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks* (**arXiv:2606.10066**, June 2026) already audited Qwen2.5-VL on `OmniMedVQA`, `SLAKE`, `PathVQA`, and `VQA-RAD`. | **Low novelty.** |
| **Temporal order shuffling on surgical endoscopy (`EndoVis`/`CholecT50`)** | **Crowded.** *SurgViVQA* (Apr 2026), *SurgTEMP* (Mar 2026), *MedStreamBench* (Mid 2026), and MICCAI temporal robustness papers already probe frame-order sensitivity in laparoscopic/endoscopic video. | **Moderate/Crowded** and misaligned with candidate's neurology/MSK ultrasound background. |
| **Multi-frame radiology/ultrasound progressive cue removal + cross-frame redundancy & diff-map audit on `MedFrameQA`** | *MedFrameQA* (Yu et al., EMNLP 2025, `arXiv:2505.16964`) established multi-frame diagnostic VQA (2–5 ordered frames/item) and noted MLLMs underperform, **but no published work applies**: (1) a 5-stage progressive spatiotemporal cue-removal ladder (text-only vs. single-frame vs. true derangement order-shuffle vs. partial last-frame mismatch), (2) DRAMA/MUSTARD-style inter-frame redundancy correlation & difference-salience augmentation, or (3) `video_id`-deduplicated Thinking-RFT split export. | **High, unoccupied novelty** uniting every thread of TRAI Lab + candidate's CV. |

---

## 3. Phase 2 — Expanded 7-Dataset Comparison & Caution Matrix

We evaluated the 4 initial candidate datasets plus 3 newly discovered public clinical benchmarks:

| Dataset | Access / License / Size | Legal & DUA Risks | Methodological Confounders | Compute & Local Dev Feasibility | Alignment (Candidate CV + Prof. Lo) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `MedXpertQA-MM`** (TsinghuaC3I, ICML 2025) | Ungated HF, MIT, ~520 MB (`images.zip` + 2,000 test items) | **Low risk** (MIT). | **Scooped by *MIRAGE* (arXiv:2603.21687)**; mostly single static images (79% 1-image), so cannot test temporal dynamics or MUSTARD/DRAMA redundancy. | **High** (Colab T4 / CPU mock). | Moderate (misses spatiotemporal & neurology/MSK ultrasound synergy). |
| **2. `EchoNet-Dynamic`** (Stanford AIMI) | Gated via Redivis + Stanford Research DUA, ~7 GB (10,030 AVI videos) | **High friction:** Explicit **no-redistribution** & non-commercial DUA; cannot bundle raw clips or publish raw frames freely. | Lacks natural-language VQA/reasoning chains out-of-the-box; requires constructing synthetic QA pairs (risk of weak baselines); already heavily benchmarked (`EchoVLM`, `Echo-E³Net`). | **Moderate/Heavy** (~7 GB video download + video encoder VRAM). | Good for MUSTARD, but poor cold-email reproducibility due to gated DUA. |
| **3. `MIMIC-CXR` / `MIMIC-IV`** (PhysioNet) | Credentialed PhysioNet DUA (CITI training + approval), tens of GBs | **Severe compliance trap:** PhysioNet strictly bans sending data to **commercial/consumer APIs** (even with Zero Data Retention claims) and bans redistributing derivatives. | Mainly static CXR / tabular ICU EHR; weak link to Prof. Lo's visual spatiotemporal MLLM focus. | **Low for fast pitch** (credentialing + storage). | Strong for candidate's ICU RL auditing, weak for TRAI Lab's visual MLLM track. |
| **4. `OpenNeuro Emo-FilM` (`ds004892`)** | OpenNeuro **CC0**, 30 subjects × 14 movie clips (~40+ GB BIDS NIfTI) | **Zero DUA friction** (CC0). | High neuroimaging preprocessing overhead (fMRIPrep/parcellation, HRF lag alignment) makes end-to-end verification in a weekend cold-email repo brittle. | **Low for fast MLLM pitch** (large NIfTI I/O). | **Exceptional Phase-2 thesis synergy** (*StimuVAR* + candidate's *NeuroImage* naturalistic fear fMRI), bad as a 48-hour MLLM pilot. |
| **5. `MedFrameQA`** *(New Candidate — EMNLP 2025)* | **Ungated HF** (`SuhaoYu1020/MedFrameQA`), **CC-BY-4.0**, 2,851 multi-frame items (~570 MB Parquet or on-demand API) | **Minimal risk** (CC-BY-4.0, zero gating, redistributable manifest). | **Hidden confounder discovered during schema audit:** Multiple questions share the same `video_id` (within-video clustering & train/test leakage risk if unmitigated); ~35% of prompts do not explicitly state temporal order words. | **Ideal:** 200 deduplicated multi-frame items (~550 JPEGs) fit on Windows CPU + single Colab T4 (4-bit Qwen2.5-VL-3B/7B). | **Maximum alignment:** `central_nervous_system` (TBI/ICH CT & MRI), `musculoskeletal_system` (PM&R), `ultrasound` (#2 modality) + all 4 TRAI Lab themes! |
| **6. `CAMUS`** *(New Candidate)* | Ungated HF mirrors, **CC-BY-NC-SA 4.0**, 500 cardiac ultrasound NIfTI exams (3.3 GB) | Non-commercial ShareAlike only. | Only ED and ES frames carry expert masks; lacks VQA/reasoning ground truth; point-tracking & conditioning-bias papers already exist (2026). | Moderate (3.3 GB NIfTI parsing). | Good for ultrasound, lacks reasoning QA structure. |
| **7. `GMAI-MMBench` / `OmniMedVQA`** *(New Candidates)* | `GMAI-MMBench` **gated** on HF; `OmniMedVQA` **CC-BY-NC-4.0** | `GMAI-MMBench` gates downloads; `OmniMedVQA` mixes 73 heterogeneous licenses. | `OmniMedVQA` already audited for Qwen2.5-VL contamination (`arXiv:2606.10066`); predominantly single-frame label classification converted to VQA templates. | Moderate. | Weak novelty & template-shortcut artifacts. |

---

## 4. Phase 3 — Winning Project Selection: `MedFrame-Audit`

### Why `MedFrameQA` + `MedFrame-Audit` Is the Optimal Pitch Project
1. **Unoccupied Scientific Niche:** Bridges *When Demonstrations Fail* (progressive cue removal), *DRAMA* (attention/frame redundancy), *MUSTARD* (static vs. spatiotemporal dynamics & difference-map augmentation), and *From Shortcuts to Reasoning* (shortcut-hardened RL split export) on **genuine multi-frame clinical sequences** (`CT`, `ultrasound`, `MRI`, `X-ray`).
2. **Authentic Candidate Narrative:** Directly features **`central_nervous_system`** (traumatic brain injury / hematoma CT/MRI progression), **`musculoskeletal_system`** (PM&R), and **`ultrasound`** without forcing artificial fMRI or gated PhysioNet dependencies into a weekend MLLM audit.
3. **Zero Legal/Reproducibility Friction:** **CC-BY-4.0**, ungated, deterministic `pilot_manifest.jsonl` + SHA-256 checksum, runs `--mock` end-to-end on Windows CPU and real inference (`Qwen2.5-VL-3B/7B-Instruct`, `bfloat16` / 4-bit) on a single Colab T4/A100.

### Formal Hypotheses
- **H1 (Static & Text Shortcut Reliance):** Open-weight MLLMs solve a substantial fraction of `full_ordered`-correct multi-frame clinical questions using either text priors alone (`text_only`) or a single static snapshot (`single_frame`), leaving True Multi-Frame Synthesis much lower than headline accuracy.
- **H2 (Order Blindness on Chronological Sequences):** Under strict frame derangement (`shuffled_order`, where $\pi(i) \neq i$ for all $i$), MLLMs exhibit high **Order Blindness**—maintaining the identical `full_ordered` prediction—even on `order_explicit` clinical prompts (e.g., *"in the later-stage image"*).
- **H3 (Partial-Sequence Contradiction Blindness):** Corrupting only the final frame $I_K$ with a cross-system scan (`frame_mismatched`) frequently leaves the model's prediction unchanged, proving late-frame visual neglect.
- **H4 (Redundancy Coupling & Training-Free Diff-Map Mitigation):** Higher inter-frame visual redundancy ($R_{\text{seq}}$) correlates positively with single-frame shortcut success, while appending a training-free MUSTARD-style **Frame-Difference Salience Map** (`diff_augmented`) improves accuracy on low-redundancy/high-change sequences.

### Concrete Mitigations for Identified Confounders
| Caution / Confounder | Concrete Engineering Mitigation Implemented in `med-spatiotemporal-audit/` |
| :--- | :--- |
| **Within-video clustering & leakage (`video_id` reuse)** | `deduplicate_by_video_id()` selects **strictly 1 item per unique `video_id`** prior to stratified sampling, and `export_rl_shortcut_hardened_splits()` enforces zero `video_id` overlap across `train/val/test`. |
| **Expiring HF signed image URLs** | `01_prepare_data.py` downloads all sampled frame JPEGs locally into `data/raw/images/` and hashes only deterministic relative POSIX paths in `pilot_manifest.jsonl`. |
| **Order-explicit vs. order-agnostic questions** | `detect_order_explicit()` tags every item so `shuffled_order` accuracy drop and Order Blindness are reported separately for `order_explicit == True` vs. `False`. |
| **Degenerate frame shuffles** | `deterministic_derangement()` guarantees $\pi(i) \neq i$ for every frame ($K \ge 2$), avoiding accidental identity/near-identity shuffles. |
| **Silent parse failures inflating accuracy** | Multi-stage regex parser logs `parse_failed: true` and always counts failed parses as incorrect while reporting exact parse-failure rates. |

### Cold-Email Follow-Up Trajectory (Phase-2 Lab Roadmap)
In the pitch email to Prof. Lo, `MedFrame-Audit` serves as the concrete, reproducible code artifact demonstrating alignment with *When Demonstrations Fail*, *DRAMA*, *MUSTARD*, and *From Shortcuts to Reasoning*. Once in the lab, two natural follow-up tracks leverage the candidate's full background: (1) applying Thinking-RFT on the exported `MedFrame-Audit` shortcut-hardened split, and (2) extending *StimuVAR* + `OpenNeuro Emo-FilM (ds004892)` to benchmark MLLM affective reasoning against human naturalistic fMRI fear/anxiety dynamics.
