# Cold Email Draft to Prof. Shao-Yuan Lo (NTU CSIE, TRAI Lab)

> **Status:** Draft only — do not send until you plug in your real `Qwen2.5-VL-3B-Instruct` Colab T4 metrics (`[X%]`, `[Y%]`, etc.) and repository URL.

---

**Subject:** NTU M5 (Neurobiology) — Pilot Audit Extending *When Demonstrations Fail* & *MUSTARD* to Multi-Frame Clinical MLLMs

*(Alternate Subject: Probing Spatiotemporal Shortcuts in Clinical MLLMs: A Reproducible Pilot for TRAI Lab)*

---

Dear Prof. Lo,

I am a fifth-year medical student at NTU (and in the Neurobiology Program) writing because your group’s work on diagnostic shortcut auditing and training-free spatiotemporal analysis resonates directly with my research background.

Previously, I built an OSF-registered **Offline RL credibility-auditing pipeline** for ICU treatment policies (`MIMIC-IV`), led a **naturalistic fMRI** study on subjective fear and trait anxiety (currently under revision at *NeuroImage*), and worked on clinical TBI/ICH recovery and MSK ultrasound research.

Inspired by your recent papers—specifically *When Demonstrations Fail* (SLT 2026), *DRAMA* (NeurIPS 2026), *MUSTARD* (WACV 2027), and *From Shortcuts to Reasoning*—I built a reproducible PyTorch diagnostic pilot (**MedFrame-Audit**, `[GitHub URL]`) to stress-test multi-frame clinical reasoning on `MedFrameQA` (N = 200 unique-video cases across CT, MRI, and ultrasound, deliberately avoiding static `MedXpertQA-MM` blind auditing already covered by *MIRAGE*):

- **6-Condition Progressive Spatiotemporal Cue Removal:** Isolates text-prior shortcuts, single-frame static shortcuts, strict frame-derangement **Order Blindness** (`[X%]` on order-explicit questions), and last-frame **Contradiction Blindness** (`[Y%]`).
- **Training-Free Cross-Frame Redundancy & Diff-Map Intervention:** Tests whether inter-frame visual redundancy ($R_{\text{seq}}$) predicts single-frame shortcut reliance ($\rho = [\text{value}]$) and whether a MUSTARD-style Frame-Difference Salience Map recovers multi-frame accuracy (`+[Z%]`).
- **Shortcut-Hardened RL Split:** Exports a `video_id`-deduplicated split of genuine multi-frame cases ready for verifiable-reward RL post-training.

Looking forward, I would love to explore either (1) applying **Thinking-RFT** to eliminate these spatiotemporal clinical shortcuts, or (2) extending **StimuVAR** to benchmark MLLM affective reasoning against human naturalistic fear fMRI (`OpenNeuro Emo-FilM`).

Would you have 15 minutes next week (or during a TRAI Lab meeting) to briefly discuss the pilot and potential research opportunities in your lab?

Best regards,  
**[Your Name]**  
5th-Year Medical Student, College of Medicine & Neurobiology Program, National Taiwan University  
`[Your Email]` | `[GitHub / Google Scholar / OSF Links]`
