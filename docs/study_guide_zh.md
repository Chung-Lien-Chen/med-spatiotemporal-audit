# MedFrame-Audit 核心問題、臨床重要性與必備知識指南

這份文件整理了你在與羅紹元教授（NTU CSIE, TRAI Lab）面談或進一步擴充本專案前，最核心的**研究問題意識**、**臨床價值**與**技術知識地圖**。

---

## 一、我們的研究到底想解決什麼問題？

過去一年（2025–2026），醫療多模態大型語言模型（MLLMs）在單張影像問答（如 `MedXpertQA-MM`）雖然考出高分，但 Stanford *MIRAGE*（2026.03）已經證明：**很多高分其實是「沒有看圖、靠病歷文字猜出來的」**。如果再拿單張影像去做「有圖 vs. 無圖」實驗，新意已經不夠。

因此我們把問題推進到下一個更真實、也尚未被系統性解決的瓶頸——**多幀臨床影像序列（Multi-Frame Clinical Sequences）的「時空捷徑依賴（Spatiotemporal Shortcut Reliance）」**：

> **核心研究問題：**  
> 當臨床問題真的需要比對「多張連續影像（例如不同切面、病程前後變化、治療前 vs. 治療後）」時，開源醫療 MLLM 究竟是真的看懂了**跨幀動態變化與時間順序**，還是只是在偷吃步——靠**（1）選項長度與文字先驗**、或**（2）隨便看其中單一張靜態影像（Single-Frame Shortcut）**來答對？如果我們把影像順序打亂（`shuffled_order`）或只把最後一張換成錯的器官（`frame_mismatched`），模型會不會完全沒發現？

### 六種實驗條件各自在問什麼？
| 條件 | 給模型的輸入 | 科學意義（在抓哪一種偷吃步？） |
| :--- | :--- | :--- |
| `full_ordered` | 完整順序影像 $I_1 \dots I_K$ + 題目 | **表面總分（Baseline）** |
| `text_only` | 不給圖 + 題目 | **純文字／選項長度捷徑**：沒看任何圖就能答對的比例 |
| `single_frame` | 只給中間 1 張圖 + 題目 | **單幀靜態捷徑**：不需要跨幀比對、靠單張圖就能答對的比例 |
| `shuffled_order` | 嚴格錯排順序（每張都不在原位） | **順序盲視（Order Blindness）**：題目明確寫「在後期影像中／第一張與第三張」，打亂後模型答案還一模一樣的比例 |
| `frame_mismatched` | 前 $K-1$ 張正常，**僅最後 1 張**換成別的器官 | **局部矛盾盲視**：測試模型是不是「看第一張就下結論」，根本沒把序列看完 |
| `diff_augmented` | 原序列 + **跨幀像素差異熱圖（MUSTARD 風格）** | **無訓練介入（Training-Free Intervention）**：不用微調權重，直接把跨幀變化視覺化給模型看，能否真正救回動態推理表現？ |

### 本地端無 GPU 已經先發現的兩個真實資料集證據（`scripts/00_dataset_audit.py`）
1. **`video_id` 隱性群聚與洩漏（Within-Video Clustering）：** `MedFrameQA` 測試集 `2,851` 題其實只來自 **`539` 支不重複影片**（`94.1%` 題目位於多題影片、單一影片最多高達 `131` 題）。若直接做一般隨機 train/test split 會嚴重資料洩漏；本專案全面實作 `1 題 / video_id` 去重與 zero-overlap RL 切分。
2. **極端「最長選項」文字捷徑：** 完全不看影像與題目，只選字數最長的選項就能拿到 **`40.2%`** 正確率（六選一隨機猜只有 `16.7%`，$p = 2.11\times 10^{-195}$）。這解釋了為什麼臨床 MLLM 若不經過線索移除審計，很容易誤判模型能力。

---

## 二、為什麼這件事在臨床上有高度重要性？

單張影像 AI（例如判斷一張胸腔 X 光有沒有氣胸）和真實臨床工作流有巨大落差。真正在醫院裡，醫師做決策幾乎都依賴**序列對比與動態演化**：

1. **神經內外科 / 急診外傷（`central_nervous_system` — TBI / ICH 腦出血追蹤）：**  
   臨床上評估外傷性腦出血（ICH）是否擴大、腦水腫與中線偏移（midline shift）是否惡化、或血塊是否吸收，靠的是**初診 CT vs. 追蹤 CT** 的時序比較。如果 AI 出現**順序盲視（Order Blindness）**——把「出血吸收中」與「再出血惡化」當成同一件事——可能導致延誤開刀或錯誤評估病況。
2. **復健科 / 骨科（`musculoskeletal_system` & `ultrasound` — MSK 動態超音波與連貫切面）：**  
   肌肉骨骼超音波（例如肩旋轉肌袖撕裂、肌腱半脫位、韌帶穩定度或關節積液）本質上是**動態掃查（cine-loop）**，單憑一張靜態截圖常有假影（anisotropy）。如果 AI 只靠單幀靜態捷徑或忽略最後幾幀的掃查矛盾，診斷可信度就會在真實床邊超音波掃描時大幅崩壞。
3. **跨系統多期別與療效評估（腫瘤/血管影像追蹤）：**  
   例如主動脈剝離/動脈瘤序列、電腦斷層血管攝影（CTA）多期相（arterial vs. delayed phase）或腫瘤化療前後對比，**「時間順序」直接決定病理意義**（增強 vs. 洗脫 washout）。抓出並量化模型對序列末尾異常的忽略（`frame_mismatched`），是醫療 AI 上線前不可或缺的安全審計（Safety Audit）。

---

## 三、你需要掌握的必備知識地圖（面談前快速掌握即可）

你不需要從零重寫底層 CUDA，但建議清楚理解以下 5 個模組的原理與各自對應的臨床/CS 概念：

### 1. MLLM 如何看「多張圖」（Multi-Image Vision-Language Models）
- 以 `Qwen2.5-VL` 為例：影像會經過 Vision Transformer（ViT）切成 patch，再透過視覺-語言投影器轉成一連串 **visual tokens**，依序拼進文字 prompt 的 `<image>` 插槽送入 LLM。
- **為什麼會有 Single-Frame Shortcut 與 Order Blindness？**  
  因為多張圖合起來會產生上千個 visual tokens，自回歸語言模型的注意力很容易只集中在前幾張圖（attention sink）或被臨床專有名詞（text prior）壓過，導致後面幾張圖雖然塞進去了，卻幾乎沒參與決策。
- **工程常識（Colab T4 為什麼要開 4-bit + `float16` + `max_pixels`）：**  
  Colab T4 只有 15 GB VRAM 且不支援原生 `bfloat16`（算力架構 `sm_75`）。把權重量化成 **NF4 4-bit**（`bitsandbytes`）、計算型別設成 `float16`，並限制每張圖的 token 上限（`max_pixels = 512 * 28 * 28`），才能讓最多 5–6 張圖的推論穩定不 OOM。

### 2. Progressive Cue Removal（漸進式線索移除）與對照設計
- 來自羅老師團隊的 *When Demonstrations Fail*（SLT 2026）：核心思想是**控制變因、逐層剝離資訊線索**，不要只看一個總正確率。
- **排列學小細節（為什麼我們用 Sattolo Derangement 而不是 `random.shuffle`）：**  
  對於 $K=2$ 或 $K=3$ 幀的題目，普通隨機洗牌有 $1/2$ 到 $1/3$ 的機率根本沒動或部分幀留在原位！我們實作嚴格**錯排（derangement, $\pi(i) \neq i\ \forall i$）**，確保每張圖都確定離開原本的時間位置，避免稀釋順序盲視的測量靈敏度。

### 3. 連結 *DRAMA*（NeurIPS 2026）與 *MUSTARD*（WACV 2027）的無訓練動態指標
- **Inter-Frame Redundancy（跨幀冗餘度 $R_{\text{seq}}$）：** 計算相鄰兩幀灰階影像的歸一化互相關（Normalized Cross-Correlation, NCC）。$R_{\text{seq}}$ 越接近 1，代表相鄰影格幾乎長得一樣（高冗餘，容易誘發 Single-Frame Shortcut）。
- **Change Energy（變化能量 $E_\Delta$）與 Frame-Difference Salience Map：** 計算相鄰影格像素絕對差的平均值（$L_1$ 差異），並用 `inferno` 熱力圖疊加在最後一張影像上。這讓 MLLM 不必重新訓練權重，就能直接看見「跨幀到底哪裡在變」（對應 *MUSTARD* 用光流/動態增強模態讓 MLLM 看見動態異常的精神）。

### 4. 統計檢定與因果/審計嚴謹度
- **McNemar's Test（配對檢定）：** 因為同一個題目都在跑 `full_ordered` 與 `text_only`（或 `shuffled_order`），屬於**成對二元資料（paired binary outcomes）**，不能用一般獨立卡方檢定，必須看兩條件「對錯不一致的樣本數（discordant pairs $n_{10}, n_{01}$）」來算 exact binomial $p$-value。
- **Bootstrap 95% 信心區間：** 對題目索引重抽樣 1,000 次（`seed=42`），能同時對「條件比例型指標」（如單幀捷徑率）給出穩健的非參數信心區間。
- **Spearman $\rho$ 與 Kruskal-Wallis $H$：** 檢驗非線性單調相關（$R_{\text{seq}}$ vs. 單幀捷徑率）以及跨影像模態（CT/MRI/Ultrasound）的冗餘度差異。
- **絕對不可丟棄 Parse Failures：** 任何模型沒按格式輸出 `Final Answer: <LETTER>` 的樣本一律標記 `parse_failed: true` 並計為答錯，防止只算成功解析樣本造成虛高偏差。

### 5. 從審計走向治療：Thinking-RFT 與 Offline RL 的連結
- 你過去做過 **Offline RL 臨床策略審計**，核心就在問「模型學到的高報酬策略是不是靠資料偏差或未測量混淆因子偷吃步？」
- 羅老師 2026 年的 *From Shortcuts to Reasoning* 做的也是同一件事的鏡像：**先用線索審計抓出捷徑題，再用可驗證獎勵（verifiable rewards, e.g. GRPO/RLVR）逼模型寫出真正依據多幀證據的推理鏈（Thinking-RFT）**。
- 因此我們自動匯出的 `rl_shortcut_hardened_splits.json`（只保留 `text_only` 錯且 `single_frame` 也錯、且嚴格按 `video_id` 隔離的題目）就是直接對接下游 RL 後訓練的橋樑。

---

## 四、寄信前最後 4 步 Checklist

1. **在 Google Colab T4 跑完實測（約 15–25 分鐘）：**  
   將桌面的 `med-spatiotemporal-audit-colab.zip`（僅約 2.5 MB）上傳到 Colab，打開 `notebooks/run_medframe_audit_colab_t4.ipynb`，選 `T4 GPU` 從頭執行到尾，下載 `medframe_audit_results.zip`。
2. **檢視真實數字與案例：**  
   打開實測生成的 `results/summary_report.md` 與 4 張 300 DPI 圖表，挑出 1–2 個真實 `central_nervous_system` 或 `ultrasound` 的精彩失敗案例（例如模型順序被打亂卻照樣講出一樣結論）。
3. **推上 GitHub（設為 Public 或附上連結）：**  
   本地已初始化好 `.git` 與 `.gitignore`（原始圖片不會被誤傳上去），`git add . && git commit && git push` 即可把乾淨的專案推上 GitHub。
4. **把真實數字填入 `docs/cold_email_draft_zh.md` 再寄出：**  
   記得確認信裡**全部**寫的是真實模型實測數字（絕不放 mock 數字），並在信末附上你的簡歷 PDF 與 GitHub / OSF 連結。
