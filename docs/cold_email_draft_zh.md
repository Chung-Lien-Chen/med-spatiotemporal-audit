# 寄給羅紹元教授（NTU CSIE, TRAI Lab）的中文 Cold Email 草稿

> **狀態：僅為草稿（尚未寄出）**  
> **寄出前必做：** 請先打開 [notebooks/run_medframe_audit_colab_t4.ipynb](../notebooks/run_medframe_audit_colab_t4.ipynb) 在免費 Colab T4 上跑完 `Qwen/Qwen2.5-VL-3B-Instruct`（4-bit），把下方 `[填入 Colab 實測數字]` 與 `[GitHub 連結]` 補齊後再寄出。

---

**主旨建議 1（最推薦）：**  
臺大醫學系大五（神經生物學程）學生｜延伸 *When Demonstrations Fail* 與 *MUSTARD* 診斷多幀醫療影像 MLLM 時空捷徑的先導實驗（附可重現程式碼）

**主旨建議 2（簡潔版）：**  
臺大醫學系大五學生請益：臨床多幀影像 MLLM 的漸進式線索移除與跨幀冗餘審計（MedFrame-Audit）

---

羅教授您好：

我是臺大醫學系五年級、同時修習神經生物學程的學生 **`[您的姓名]`**。最近仔細研讀貴實驗室（TRAI Lab）在多模態推理可信度與無訓練機制分析上的幾篇最新論文——包含 ***When Demonstrations Fail***（SLT 2026）、***DRAMA***（NeurIPS 2026）、***MUSTARD***（WACV 2027）與 ***From Shortcuts to Reasoning***（arXiv:2606.09092）——對您以「漸進式線索移除（Progressive Cue Removal）」拆解捷徑依賴、再接續可驗證獎勵強化學習（Thinking-RFT）的研究脈絡非常有共鳴。

在研究背景上，我過去曾主導 OSF 預註冊的 **ICU 離線強化學習（Offline RL）可信度審計管線**（`MIMIC-IV` / `SCRIPT` 臨床軌跡與合成失敗測試），第一作者**自然刺激 fMRI（naturalistic fMRI）研究**（探討特質焦慮與主觀恐懼神經表徵，目前在 *NeuroImage* 審查中），並參與外傷性腦損傷（TBI/ICH）預後及肌肉骨骼超音波（MSK ultrasound）相關臨床研究。

由於單張靜態醫療問答（如 `MedXpertQA-MM`）的純文字「盲測幻覺」近期已被 Stanford *MIRAGE*（2026.03）探討過，我將研究聚焦到**真正具有臨床時間/切片序貫性的多幀醫療影像序列**（`MedFrameQA`：`CT`、`MRI`、`ultrasound` 等），並獨立建置了可完全重現的 PyTorch 診斷先導專案 **`MedFrame-Audit`**（`[GitHub 連結]`）：

1. **原始資料集底層取證（已實測完成，無模型依賴）：**  
   針對 `MedFrameQA` 全數 `2,851` 題進行審計時，我們發現兩個過去容易忽略的結構性偏差——全集題目其實只來自 **`539` 支不重複影片**（`94.1%` 題目群聚於多題影片、單一影片最多高達 `131` 題，若隨機切分資料極易造成跨幀洩漏）；此外，完全不看影像、只選最長選項的盲測規則即可達 **`40.2%`** 準確率（遠高於六選一隨機基準 `16.7%`，$p = 2.11 \times 10^{-195}$）。因此我們在實驗中嚴格實作 `1 題 / video_id` 去重分層抽樣（`N = 200` 獨立病例，SHA-256 鎖定）。
2. **六階段漸進式時空線索移除（`Qwen2.5-VL-3B-Instruct` 實測）：**  
   將線索移除階梯從靜態推向時空維度，區分文字先驗捷徑（`text_only`：`[填入]%`）、單幀靜態捷徑（`single_frame`：`[填入]%`）、真多幀整合率（`[填入]%`），並以嚴格無固定點排列（derangement）測量時序明顯題型的**順序盲視率（Order Blindness：`[填入]%`）**，以及僅抽換最後一幀造成的**局部矛盾盲視率（`[填入]%`）**。
3. **跨幀冗餘與無訓練差異圖干預（連結 *DRAMA* 與 *MUSTARD*）：**  
   實際計算各臨床影像序列的跨幀相關性冗餘指標 $R_{\text{seq}}$（各模態中位數分布顯著不同）與跨幀變化能量 $E_\Delta$，檢驗高冗餘序列是否誘發單幀捷徑（$\rho = [\text{填入}]$），並測試在無須微調的情況下附加 **Frame-Difference Salience Map（`diff_augmented`）** 是否能提升多幀推理準確率（`[+/-填入]%`），同時匯出零影片重疊的 `train/val/test` 難題切分供後續 **Thinking-RFT** 後訓練使用。

未來若有機會加入貴實驗室，我希望能延伸兩個與我臨床/神經科學背景緊密互補的方向：（一）針對上述「無捷徑可走」的多幀臨床序列進行 **Thinking-RFT** 後訓練，真正消除順序盲視與單幀捷徑；（二）延伸貴實驗室的 ***StimuVAR*** 框架，將多模態情感/心智理論推理對齊至公開自然刺激 fMRI（如 `OpenNeuro Emo-FilM`）的真實人腦恐懼與情緒動態。

不知教授下週或近期 TRAI Lab 例會後，是否方便撥冗 15 分鐘讓我向您簡短請益這份先導實驗的發現與加入研究的可能性？隨信附上專案連結與簡歷，非常感謝您的時間！

敬祝  
研安

**`[您的姓名]`**  
國立臺灣大學醫學院醫學系五年級 / 神經生物與認知科學學程  
`[您的 Email]` ｜ `[GitHub / Google Scholar / OSF 連結]`
