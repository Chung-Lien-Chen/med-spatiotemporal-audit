# Cold Email Draft to Prof. Shao-Yuan Lo (NTU CSIE, TRAI Lab) — Real L4 Results Included

> **Status:** Draft only (NOT sent). All empirical numbers below are verified from our NVIDIA L4 runs (`Qwen/Qwen2.5-VL-3B-Instruct` & `Qwen/Qwen2.5-VL-7B-Instruct`) and `MedFrameQA` dataset forensics. Fill in only your personal signature fields before sending.

---

**Subject:** NTU M5 (Neurobiology) — Pilot Audit Extending *When Demonstrations Fail* & *DRAMA* to Multi-Frame Clinical MLLMs (Code & L4 Results)

Dear Prof. Lo,

I am a fifth-year medical student at NTU (and in the Neurobiology Program) writing because your group’s work on diagnostic shortcut auditing and training-free spatiotemporal mechanisms aligns directly with my research background.

Previously, I led an OSF-registered **Offline RL credibility-auditing pipeline** for ICU treatment policies (`MIMIC-IV` / `SCRIPT`), first-authored a **naturalistic fMRI** study on subjective fear and trait anxiety (currently under revision at *NeuroImage*), and worked on clinical TBI/ICH recovery and MSK ultrasound research.

Since single-image text-only "mirage" effects on `MedXpertQA-MM` were recently examined in Stanford’s *MIRAGE* (March 2026), I focused on **truly sequential multi-frame clinical imaging** (`MedFrameQA`: CT, MRI, ultrasound) and built a reproducible PyTorch audit repository (**MedFrame-Audit**, https://github.com/Chung-Lien-Chen/med-spatiotemporal-audit), testing `Qwen2.5-VL-3B` (`bfloat16`) and `Qwen2.5-VL-7B` (4-bit) on an NVIDIA L4 across three empirical probes:

1. **Dataset Forensics (`N = 2,851`):** All 2,851 test questions stem from only **539 unique `video_id`s** (`94.1%` in multi-question videos, up to `131` Qs/video), and a zero-vision `longest_option` heuristic scores **40.2%** vs. `16.7%` chance ($p = 2.11\times 10^{-195}$). We enforce strict `1 Q / video_id` deduplication (`N = 200`, SHA-256 locked).
2. **Zero-Truncation Spatiotemporal Cue Removal (`3B` → `7B`):** After finding that 256-token CoT verbosity caused `19.5%–21.5%` multi-frame truncation (vs. `4.5%` single-frame), we extracted exact single-pass choice logits (`0%` parse failures). Scaling from `3B` to `7B` **does not resolve spatiotemporal shortcuts**: `full_ordered` achieves only **44.5% (`3B`) / 43.0% (`7B`)** vs. `text_only` **40.5% / 38.5%** and `single_frame` **43.0% / 44.0%**, with **True Multi-Frame Synthesis at just 6.0% (`3B`) / 5.5% (`7B`)**. Under strict frame derangement, **Order Blindness on order-explicit prompts reaches 86.5% (`3B`) / 87.6% (`7B`)**, and swapping only the final frame yields **83.5% (`3B`) / 72.0% (`7B`) Last-Frame Contradiction Blindness** (in qualitative cases, the model explicitly notes the discordant spinal/adrenal MRI yet keeps the exact same diagnosis).
3. **Training-Free Redundancy Pruning (*DRAMA-Med*) & Contrastive Debiasing:** Pruning redundant frames ($R_{\text{seq}} > 0.65$) cuts **19.2%** of visual tokens (`1.19×–1.24×` speedup) while slightly improving accuracy (**45.0% `3B` / 44.0% `7B`**), whereas `single_frame` cuts **64.1%** of visual tokens with zero significant accuracy loss ($p = 0.690 / 0.864$). Conversely, inference-time Visual-Lift contrastive debiasing ($\log P_{\text{vis}} - \alpha \log P_{\text{text}}$) reduces longest-option bias (`28.0% → 18.0%`) but degrades accuracy (`43.0% → 25.5%`, $p = 1.11\times 10^{-5}$), showing that post-training (**Thinking-RFT**) is genuinely needed when visual representations are ungrounded.

Looking forward, I would love to explore either (1) applying **Thinking-RFT** on our exported `video_id`-isolated split (`rl_shortcut_hardened_splits.json`), or (2) extending **StimuVAR** to align MLLM affective reasoning with human naturalistic fear fMRI (`OpenNeuro Emo-FilM`).

Would you have 15 minutes in the coming week to briefly discuss these findings and potential research opportunities in TRAI Lab?

Best regards,  
**[Your Name]**  
5th-Year Medical Student, College of Medicine & Neurobiology Program, National Taiwan University  
`[Your Email]` | `[GitHub / Google Scholar / OSF Links]`
