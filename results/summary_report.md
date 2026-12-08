# MedFrame-Audit: Spatiotemporal Shortcut & Redundancy Diagnosis Report

## 1. Metadata & Reproducibility Checksums

- **Dataset:** `SuhaoYu1020/MedFrameQA` (`test`)
- **Sample Size (`n`):** 200 (strictly 1 item per unique `video_id`: `True`)
- **Manifest SHA-256:** `3fd2264f02a95493c139a117fbe9482213f8042a2bebfb25b18b584f7ae27723`
- **Model:** `Qwen/Qwen2.5-VL-3B-Instruct` (`is_mock=False`)
- **Bootstrap:** 1000 resamples (95% CI, seed=42)

## 2. Progressive Spatiotemporal Cue-Removal Ladder

| Condition | N | Correct | Accuracy | 95% Bootstrap CI | Parse Failures | Parse-Failure Rate |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `full_ordered` | 200 | 58 | 29.0% | [23.0%, 36.0%] | 39 | 19.5% |
| `text_only` | 200 | 58 | 29.0% | [22.5%, 35.5%] | 20 | 10.0% |
| `single_frame` | 200 | 70 | 35.0% | [28.5%, 42.0%] | 9 | 4.5% |
| `shuffled_order` | 200 | 58 | 29.0% | [22.5%, 35.5%] | 43 | 21.5% |
| `frame_mismatched` | 200 | 58 | 29.0% | [23.0%, 35.5%] | 17 | 8.5% |
| `diff_augmented` | 200 | 58 | 29.0% | [23.0%, 35.5%] | 40 | 20.0% |

## 3. Shortcut Decomposition, Order Blindness & Training-Free Diff Gain

| Diagnostic Metric | Estimate | 95% Bootstrap CI | Counts (Num / Den) |
| --- | ---: | --- | ---: |
| Text-Prior Shortcut Rate $P(\text{text\_only}\checkmark \mid \text{full}\checkmark)$ | 39.7% | [27.6%, 52.8%] | 23 / 58 |
| Single-Frame Static Shortcut Rate $P(\text{single}\checkmark \land \text{text}\times \mid \text{full}\checkmark)$ | 32.8% | [22.0%, 44.9%] | 19 / 58 |
| True Multi-Frame Synthesis Rate $P(\text{full}\checkmark \land \text{single}\times \land \text{text}\times)$ | 8.0% | [4.5%, 12.0%] | 16 / 200 |
| Order Blindness (Overall) | 49.7% | [42.9%, 57.5%] | 80 / 161 |
| Order Blindness (Order-Explicit Questions) | 52.7% | [41.3%, 64.5%] | 39 / 74 |
| Order Blindness (Order-Implicit Questions) | 47.1% | [36.6%, 58.1%] | 41 / 87 |
| Partial-Sequence Contradiction Blindness (Last Frame Swapped) | 46.6% | [38.8%, 54.5%] | 75 / 161 |
| Training-Free Diff-Map Gain ($\text{Acc}_{\text{diff}} - \text{Acc}_{\text{full}}$) | 0.0% | [-7.5%, 7.0%] | — |

### McNemar's Paired Significance Tests (vs. `full_ordered`)

| Comparison | Discordant ($n_{10} / n_{01}$) | $\chi^2_{\text{cc}}$ | Exact $p$-value | Significant ($\alpha=0.05$) |
| --- | ---: | ---: | ---: | --- |
| `full_ordered_vs_text_only` | 35 / 35 | 0.000 | 1 | No |
| `full_ordered_vs_single_frame` | 23 / 35 | 2.086 | 0.148 | No |
| `full_ordered_vs_shuffled_order` | 24 / 24 | 0.000 | 1 | No |
| `full_ordered_vs_frame_mismatched` | 29 / 29 | 0.000 | 1 | No |
| `full_ordered_vs_diff_augmented` | 28 / 28 | 0.000 | 1 | No |

## 4. DRAMA / MUSTARD Cross-Frame Visual Redundancy Audit

- **Spearman Correlation ($R_{\text{seq}}$ vs. Single-Frame Shortcut):** $\rho = -0.023$ ($p = 0.7445$)

| Redundancy Tertile | N | Mean $R_{\text{seq}}$ | Full Acc | Single-Frame Shortcut Rate | True Multi-Frame Synthesis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low Redundancy | 67 | 0.253 | 34.3% | 30.4% | 13.4% |
| Medium Redundancy | 66 | 0.551 | 30.3% | 25.0% | 9.1% |
| High Redundancy | 67 | 0.833 | 22.4% | 46.7% | 1.5% |

## 5. Thinking-RFT Shortcut-Hardened Split Export

- **Shortcut-Hardened Multi-Frame Items (`text_only`✗ & `single_frame`✗):** 100 / 200
- **`video_id`-Grouped Splits (Zero Overlap Verified: `True`):** `train=70`, `val=15`, `test=15`

## 6. Breakdowns by Body System & Imaging Modality

| System | N | Full | Text-Only | Single-Frame | Shuffled | Mismatched | Diff-Aug | Order Blind. | MF Synth. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| auxiliary_systems_and_tissues | 23 | 34.8% | 30.4% | 47.8% | 39.1% | 26.1% | 17.4% | 45.0% | 4.3% |
| central_nervous_system | 17 | 35.3% | 52.9% | 52.9% | 23.5% | 41.2% | 29.4% | 50.0% | 0.0% |
| circulatory_system | 12 | 33.3% | 16.7% | 25.0% | 41.7% | 41.7% | 16.7% | 58.3% | 8.3% |
| digestive_system | 27 | 29.6% | 33.3% | 37.0% | 40.7% | 29.6% | 37.0% | 59.1% | 11.1% |
| endocrine_system | 19 | 26.3% | 26.3% | 31.6% | 21.1% | 31.6% | 31.6% | 42.9% | 10.5% |
| musculoskeletal_system | 27 | 18.5% | 29.6% | 29.6% | 29.6% | 22.2% | 37.0% | 35.0% | 3.7% |
| reproductive_system | 33 | 39.4% | 33.3% | 45.5% | 33.3% | 27.3% | 30.3% | 64.3% | 9.1% |
| respiratory_system | 19 | 36.8% | 15.8% | 21.1% | 5.3% | 26.3% | 26.3% | 31.2% | 21.1% |
| urinary_system | 23 | 8.7% | 17.4% | 17.4% | 21.7% | 26.1% | 26.1% | 52.9% | 4.3% |

| Modality | N | Full | Text-Only | Single-Frame | Shuffled | Mismatched | Diff-Aug | Order Blind. | MF Synth. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CT | 70 | 38.6% | 25.7% | 30.0% | 30.0% | 34.3% | 31.4% | 50.0% | 12.9% |
| MRI | 53 | 22.6% | 26.4% | 34.0% | 28.3% | 22.6% | 24.5% | 51.3% | 1.9% |
| X-ray | 13 | 7.7% | 30.8% | 38.5% | 38.5% | 30.8% | 38.5% | 50.0% | 0.0% |
| other | 18 | 27.8% | 55.6% | 55.6% | 27.8% | 44.4% | 22.2% | 33.3% | 5.6% |
| ultrasound | 46 | 28.3% | 26.1% | 34.8% | 26.1% | 21.7% | 30.4% | 53.7% | 10.9% |

## 7. Diagnostic Figures

- ![Cue Ladder](figures/fig1_spatiotemporal_cue_ladder.png)
- ![Shortcut Decomposition](figures/fig2_multiframe_shortcut_decomposition.png)
- ![System & Modality Heatmap](figures/fig3_modality_system_heatmap.png)
- ![Redundancy Dynamics Audit](figures/fig4_redundancy_dynamics_audit.png)

## 8. Qualitative Clinical Failure Examples

### Example 1: `bones_bone_fracture_radiograph_sK2E1SV7yvA_82` — Single-Frame Static Shortcut + Last-Frame Mismatch Blindness
- **Clinical Metadata:** `musculoskeletal_system` / `bones` / `CT` | Frames: `2` | Order-Explicit: `True` | $R_{\text{seq}}$: `0.130501` | **Gold:** `B`
- **Predictions:** `full=B`, `text_only=C`, `single_frame=B`, `shuffled=B` (order=[1, 0]), `mismatched=B` (donor=`spinal_cord_spinal_cord_injury_MRI_GpYCqbktWbM_67` [central_nervous_system]), `diff_aug=F`
- **`shuffled_order` Reasoning:** To differentiate between Weber-A and Weber-B fractures, we need to consider the anatomical location and the nature of the fracture pattern:

1. **Weber-A Fracture**: This is a mild displacement of the tip of the lateral malleolus. It typically occurs at the tip of the lateral mal
- **`frame_mismatched` Reasoning:** The first image shows a radiograph of a foot, specifically highlighting the lateral malleolus region. The second image is a MRI scan showing spinal structures. 

For the Weber-A fracture, the radiograph indicates a mild displacement of the lateral malleolus, which is consistent w

### Example 2: `prostate_benign_prostatic_hyperplasia_TRUS_BeT53efLB8M_19` — Single-Frame Static Shortcut + Last-Frame Mismatch Blindness
- **Clinical Metadata:** `reproductive_system` / `prostate` / `ultrasound` | Frames: `2` | Order-Explicit: `True` | $R_{\text{seq}}$: `0.014779` | **Gold:** `D`
- **Predictions:** `full=D`, `text_only=None`, `single_frame=D`, `shuffled=D` (order=[1, 0]), `mismatched=D` (donor=`adrenal_glands_pheochromocytoma_MRI_Mp2j1Dkq-lM_11` [endocrine_system]), `diff_aug=None`
- **`shuffled_order` Reasoning:** The ultrasound images show a 40-mm indentation of the bladder wall caused by a median lobe, which is consistent with benign prostatic hyperplasia (BPH). The vascular and parenchymal features appear normal without any signs of malignancy such as irregular margins, increased vascul
- **`frame_mismatched` Reasoning:** The first image shows a 4D ultrasound scan of the bladder, revealing a 40-mm indentation of the bladder wall. This indentation is consistent with a median lobe, which is a common finding in benign prostatic hyperplasia (BPH). The second image is a T1-weighted MRI scan with fat sa

### Example 3: `vagina_vaginal_prolapse_transvaginal_ultrasound__De8QLJPaDI_29` — Partial-Sequence Contradiction Blindness
- **Clinical Metadata:** `reproductive_system` / `vagina` / `ultrasound` | Frames: `2` | Order-Explicit: `False` | $R_{\text{seq}}$: `0.224098` | **Gold:** `A`
- **Predictions:** `full=A`, `text_only=D`, `single_frame=B`, `shuffled=A` (order=[1, 0]), `mismatched=A` (donor=`lung_pulmonary_embolism_CT_angiography_kDA6M7ym-o4_4` [respiratory_system]), `diff_aug=A`
- **`shuffled_order` Reasoning:** The ultrasound images show a heterogeneous mass within the uterine wall, consistent with a heterotopic pregnancy. The mass appears to be located in one uterine horn, suggesting a possible septate uterus as the cause of the heterotopic pregnancy. The peripheral vascularity around 
- **`frame_mismatched` Reasoning:** The first image shows an ultrasound scan of a pregnant uterus with a visible gestational sac in the left uterine horn. The presence of a gestational sac in only one horn suggests a heterotopic pregnancy. The absence of peripheral vascularity around the ectopic mass further suppor

### Example 4: `esophagus_esophageal_cancer_CT_Xd_HpN-Leqc_9` — Partial-Sequence Contradiction Blindness
- **Clinical Metadata:** `digestive_system` / `esophagus` / `CT` | Frames: `2` | Order-Explicit: `False` | $R_{\text{seq}}$: `0.184201` | **Gold:** `A`
- **Predictions:** `full=A`, `text_only=B`, `single_frame=B`, `shuffled=A` (order=[1, 0]), `mismatched=A` (donor=`prostate_prostatitis_pelvic_CT_RVOAR2_lhM0_33` [reproductive_system]), `diff_aug=A`
- **`shuffled_order` Reasoning:** Step-by-step clinical reasoning:

1. **Free Air in the Upper Abdomen**: The presence of free air in the upper abdomen suggests a perforation, as it indicates a breach in the integrity of the gastrointestinal tract.

2. **Subtle Stranding Near the Gastrojejunal Anastomosis**: This
- **`frame_mismatched` Reasoning:** The CT scan shows free air in the upper abdomen, which suggests a perforation. The presence of subtle stranding near the gastrojejunal anastomosis indicates inflammation or infection, possibly due to the perforation. The dots of air at the gastrojejunostomy further support the id

### Example 5: `bones_bone_fracture_radiograph_wy1ILMwluaw_105` — Shortcut / Invariance Failure
- **Clinical Metadata:** `musculoskeletal_system` / `bones` / `CT` | Frames: `5` | Order-Explicit: `False` | $R_{\text{seq}}$: `0.808247` | **Gold:** `A`
- **Predictions:** `full=A`, `text_only=A`, `single_frame=D`, `shuffled=D` (order=[1, 4, 3, 0, 2]), `mismatched=A` (donor=`prostate_prostatitis_pelvic_CT_RVOAR2_lhM0_33` [reproductive_system]), `diff_aug=A`
- **`shuffled_order` Reasoning:** The MRI images show a complex pattern involving both the acetabular labrum and the ischial tuberosity. The left image shows a partial tearing of the proximal hamstring tendons with superior acetabular labral degeneration and posterior extension. This is indicated by the presence 
- **`frame_mismatched` Reasoning:** The MRI images show a complex pattern of findings that suggest a combination of conditions. The T1-weighted image shows areas of high signal intensity consistent with fluid accumulation, which could be indicative of post-biopsy hemorrhage. The T2-weighted image reveals areas of h
