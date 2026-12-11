# CLAUDE.md

復現 Mi, Ma & Toda, arXiv:2606.06200（zero-shot cross-lingual SER）。規則見 README.md 與
`configs/protocol.yaml`（凍結）。目標語言絕不能進 training / sampler / normalization /
early stopping / 超參數選擇；超參數只能看 dev task（URDU 的 *-UR 與 MELD 的 EN-EN；UR、EN 都不是 target）。

## 資料集

### MELD（EN）

音訊前處理與 DataLoader 規則：

- 建 Dataset 前，依 split 與 CSV 標註對應 WAV 路徑；排除缺檔或無法解碼的音檔，存成可用樣本清單
  （`data/manifests/EN.csv`），並記錄被排除的 split、樣本 ID 與原因。
- DataLoader 只讀篩選後的清單。不要在 `__getitem__` 遇到壞檔時回傳 None（會改變 batch 組成）。
- 保留官方 train / val(dev) / test 分組與原始標註。

已知缺檔（`configs/protocol.yaml` 的 `known_missing`）：

| split | 樣本 | 原因 | 狀態 | 來源 |
|---|---|---|---|---|
| train | dia125_utt3 | 原始發行版壞檔，FFmpeg 回報 `moov atom not found`，無法抽出音軌 | 已在本機確認 | https://github.com/declare-lab/MELD/issues/39 |
| val (dev) | dia110_utt7 | 原始 dev 發行版缺檔，與 val 少 1 筆相符 | 已在伺服器確認（prepare 列出的缺檔即此兩筆） | https://github.com/declare-lab/MELD/issues/22 |

樣本數（4 類）：我們 train 8,244 / val 896 / test 2,211；論文 Table 1 為 8,245 / 897 / 2,211。

- `xlser.prepare` 只接受「剛好缺上表兩筆」，會自動把預期數量扣掉；缺其他檔照樣報錯並列出 ID。
  因此**不要再用 `--allow-count-mismatch`**，它會放過任何差異。
- 含 EN 的 task（*→DE、*→FR）Table 1 #Samples 預期為 20,164（論文 20,165）。
- 報告結果時註明實際樣本數，以及這兩筆已排除。

轉檔：`bash scripts/meld_mp4_to_wav.sh <MELD.Raw> <meld_wav> [jobs]`（16 kHz mono，失敗清單在 `<meld_wav>/failed.txt`）。
伺服器路徑：`~/dataset/MELD/meld_wav`。manifest `data/manifests/EN.csv` 11,351 筆，split sha256 `8105357fb4f2…`。

### EMO-DB（DE）

4 類共 339 句，固定 seed 分層切分為 266 / 35 / 38，與論文一致。test 只有 38 句，
同設定不同 seed 可差到約 10 分，正式實驗跑 5 個 seed。（早期 lr 1e-3、3 seeds 的 Upper Bound
98.48 / 94.99 / 92.82 屬未凍結設定，不是正式結果；正式數字見文末。）

### URDU（UR）

300 / 20 / 80，與論文一致。UR 從來不是 target，是調超參數用的 dev 語料（另一個是 MELD 的 EN-EN）。
最初只用 URDU 選出 lr 1e-3；之後改為 URDU + MELD 共同選擇。換成 [14] 的 PEFT 後重新選擇，最終 lr = 3e-4
（見文末「架構對齊論文引用的 baseline [14]」）。

### CaFE（FR）

來源是 CAMEO（`~/dataset/CAMEO/CAMEO/data/cafe-00000-of-00001.parquet`，936 句完整版），不是原始
CaFE 資料夾。CAMEO 把原始檔名換成 hash（`file_id`），speaker 與情緒改從 `speaker_id`
（`cafe_01`…`cafe_12`）和 `emotion` 欄位取得，強度（Faible / Fort）資訊不在。

- 轉檔：`python scripts/cameo_to_wav.py <cafe parquet> <out>` → 16 kHz mono wav +
  `<out>/cameo_metadata.csv`；`xlser/corpora/cafe.py` 偵測到這份 CSV 就改讀它。
- 4 類（anger / happiness / sadness / neutral）預期 504 句，分層切成 420 / 42 / 42。
- 已在伺服器確認：936 句、7 種情緒（anger / disgust / fear / happiness / sadness / surprise 各 144，
  neutral 72）、12 位 speaker 各 78 句；CAMEO 版已是 16 kHz（原始 CaFE 為 48 kHz）。
  輸出在 `~/dataset/CaFE_cameo`，manifest `data/manifests/FR.csv` 504 筆、420 / 42 / 42，
  split sha256 `07655c53309b…`。
- CAMEO 其他語料（CREMA-D、RAVDESS…）不屬於論文的五個資料集，不使用。

### ESD（CN）

伺服器路徑 `~/dataset/ESD/Emotion Speech Dataset`（底下直接是 0001–0020；`__MACOSX` 已刪除）。
只用 Mandarin 0001–0010，每人 Neutral / Happy / Angry / Sad 各 350 句，Surprise 不用；
不採用 ESD 自帶的 train / evaluation / test，依 (speaker, 情緒) 分層切成 280 / 35 / 35，
合計 11200 / 1400 / 1400。

## Table 1 #Spk 偏差（2026-11-25）

EN→DE 的訓練集：`n_train` 20,164（= 論文 20,165 − MELD 缺檔 1 句）✅；`n_speakers` **298，論文 288**。

- 各語言 train split 的 speaker 數：EN（MELD）249、CN 10、FR 12、UR 27。
- 由論文三組 task 的 #Spk 可推得「MELD + URDU = 266」，我們是 249 + 27 = 276。
  若論文的 URDU 算資料集說明的 38 位，MELD 需為 228；若只算 train 的 27 位，MELD 需為 239。兩者都找不到可依據的規則。
  （稽核確認 URDU 檔名中整個語料只有 29 個 speaker 編號。）
- MELD speaker 名稱統一大小寫 / 空白後仍為 249；其中 101 位在 train 只出現 1–2 次，另有 `All`（多人同時說話）。
- **決定：照實保留，不為湊數字自訂過濾規則。** speaker 數只影響 speaker 對抗分類器的類別數，
  不影響情緒標籤、切分與 `n_train`。報告中註明 #Spk 與論文不同及原因不明。

### protocol hash

`protocol_sha256` 由 `configs/protocol.yaml` 的內容計算（不含註解與 `dev_tasks`），`collect_results.py`
會略過 hash 不同的 run。2026-11-24 改為此算法前的所有 run（含 35 個 *→FR Upper Bound / Baseline 1）
都屬舊 hash；正式 Table 2 由 `run_all.sh` 全部重跑。

## 已知問題：只用 MELD 訓練會崩成全猜 neutral（2026-11-24）

Baseline 1（EN→DE、EN→FR）10 個 run 中 6 個的 **MELD val UAR = 25.0、best_step = 100**：在來源端就只會
猜 neutral（MELD 4 類 neutral 佔 57%，baseline 用一般隨機 batch）。DE / FR 來源的 baseline 正常
（source val 87–100）。判斷依據只用來源端 MELD val，不看 DE / FR 結果。

- 對策候選：`class_weighted_ce`（`configs/train.yaml`，訓練列的反類別頻率，只作用於隨機 batch 的系統）。
- 驗證：`bash scripts/check_meld_training.sh 0 1 2 3`（dev task `EN-EN`：只在 MELD 上訓練 / 選模型 / 評估）。
- 決策規則：依 EN-EN 的 MELD **val** UAR 決定是否開啟，開或不開都套用到所有系統，之後凍結並全部重跑。
- 結果（2026-11-24，5 seeds）：MELD val UAR cw_false 38.6、cw_true 35.5 → **不採用**，`class_weighted_ce: false`。
- 下一個假設：lr 1e-3（在小而平衡的 URDU 上選出）對 MELD 太大。`bash scripts/tune_lr_on_meld.sh 0 1 2 3`
  在 EN-EN 補跑 lr 1e-4 / 3e-4 / 3e-3（1e-3 即 cw_false）。
- 診斷（EN-EN cw_false 訓練曲線）：所有 seed 前 300–600+ 步 ce ≈ 1.10–1.18（= MELD 類別先驗的熵 ≈ 1.12），
  val 停在 25，之後多數爬到 40–43；s3 平台期超過 patience 8 × 100 = 800 步，被提前停止（best_step 100）。
  Baseline 1 的 6 個崩潰 run 同一機制。→ **取消提前停止**：`patience: null`，固定跑 `max_steps`，取 val 最佳
  checkpoint（仍由 val 做 model selection）。依據只來自 MELD 來源端曲線。
- 因訓練規則改變，URDU 與 MELD 的 lr sweep 都在 `patience: null` 下重跑（舊 `runs_dev` 移到 `runs_dev_old`）。
- **lr 重新選擇規則（看結果前固定）**：score(lr) = (EN/CN/DE/FR-UR 的 val UAR 平均 + EN-EN 的 val UAR) / 2，
  兩個 dev 語料各佔一半，取最高者寫入 `configs/train.yaml` 並凍結；不看任何 DE / FR / CN 結果。
  `python scripts/collect_results.py runs_dev --dev --lr-score` 直接算出分數。

### 結論：lr 凍結為 3e-4（2026-11-25）

patience null 下的分數：1e-4 66.13、**3e-4 68.62**、1e-3 61.88、3e-3 59.06 → 依事先規則選 3e-4。

- 檢查過的異常：舊規則下 lr 1e-3 的 MELD 有 4/5 seed 爬到約 40，新規則下 5/5 停在 25。超參數只差 patience，
  沒有 NaN。原因是 lr 1e-3 在 MELD 上會崩塌（grad norm → 0.35、pooled feature norm 5 → 2.8、CE 回到先驗熵），
  能否先爬出平台取決於 GPU 非確定性：舊 s0 也在第 1300 步崩回 25。lr 3e-4 所有 seed 穩定學習（feature norm 5 → 7）。
- 之後所有 run 開啟 `deterministic: true`（cuDNN deterministic + `torch.use_deterministic_algorithms(warn_only=True)`），
  同 seed、同 GPU 型號應可重現。
- 2026-11-25：GPU log 顯示 50 個 run 都有 `Memory Efficient attention defaults to a non-deterministic algorithm`
  警告（wav2vec 2.0 attention 走 SDPA）。已改為 deterministic 時關閉 flash / mem-efficient / cuDNN SDPA，
  只用 math kernel。上方「正式結果」那 50 個 run 是此修正前跑的（數值有效，但不可逐位元重現）；
  最終 Table 2 由 `run_all.sh` 在修正後的程式碼上全部重跑。
- 已在 GPU（RTX 4090）驗證：DE-FR baseline1 seed 0、300 步跑兩次，每次評估的 ce / grad norm 完全相同，
  且無 non-deterministic 警告（2026-11-25，commit c674e70 之後）。
- `configs/train.yaml` 自此凍結：lr 3e-4、patience null、class_weighted_ce false、max_steps 3000。
  先前所有 Table 2 類 run（*→DE / *→FR Upper Bound、Baseline 1）都要用此設定重跑。

## 正式結果：凍結設定、尚無 CN（2026-11-25，5 seeds，UAR mean ± std）

lr 3e-4、patience null、class_weighted_ce false、deterministic true。

| | Upper Bound | 論文 | Baseline 1 | 論文 |
|---|---|---|---|---|
| EN→DE | 91.22 ± 6.5 | 97.22 | 34.20 ± 5.0 | 52.23 |
| CN→DE | 83.94 ± 13.7 | 97.22 | – | 85.42 |
| FR→DE | 92.32 ± 1.6 | 95.44 | 60.45 ± 2.4 | 73.91 |
| EN→FR | 87.50 ± 7.4 | 87.50 | 43.75 ± 4.9 | 45.83 |
| CN→FR | 90.00 ± 3.4 | 89.58 | – | 72.92 |
| DE→FR | 80.00 ± 7.9 | 81.25 | 53.33 ± 7.6 | 47.92 |

- *→FR 大致與論文一致；目標為 DE 的格子普遍偏低（FR→DE Baseline 1 比 lr 1e-3 時的 74 低 14 分）。
- **不可據此修改任何設定**：這些都是目標語言（DE / FR）的數字，Upper Bound 的 val / test 也是目標語言。
  lr 依事先規則只由 URDU + MELD 決定。與論文的差距只寫進討論（小語料對 lr / seed 敏感、論文未公開 lr）。

## 架構對齊論文引用的 baseline [14]（2026-11-26）

Mi et al. 未提供 lr、訓練長度、PEFT 細節與特徵層；其 Baseline 1 為 "as in [14]"
（Han et al., ICASSP 2025, arXiv:2409.16920，程式碼 github.com/zhan7721/Crosslingual_SER），
backbone 與 PEFT 種類完全相同。讀過 [14] 的論文與程式碼後發現：

| | [14] | 我們原本 |
|---|---|---|
| 特徵層 | 逐層分析後截斷在中間層（log 中為 3–8，從未用第 12 層） | 最後一層（12） |
| LoRA | r 8、α 16、dropout 0.1；q / k / v / out + FFN 兩層，所有保留層 | 只有 q、v，無 dropout |
| Bottleneck adapter | 768→48→768 ReLU，與 FFN 並聯 | 64 維 GELU，串接並乘純量 gate |
| Weight gating | 每層輸入乘 sigmoid(g)，g ∈ R^768、初始 1 | 誤解為每個分支一個純量 gate |
| 分類器 | MLP 768-128-16-4 | 線性（**照 Mi 的公式 11，維持線性**） |
| 最佳化 | AdamW lr 1e-4、wd 1e-5、一次一句、≤100 epoch | — |

- 已改為 [14] 的 PEFT（`xlser/model.py`），並加入 `feature_layer`（每個來源 backbone 一個值）。
  依據是引用文獻的程式碼，不是我們的目標語言結果。
- 先前所有 run（含 lr 3e-4 的選擇）都屬舊架構，作廢；`run_all.sh` 已停止。
- [14] 的層數是在它自己的資料上選的，不直接沿用。

### 新流程（每一步的規則都在跑之前固定）

1. **選層**：`python scripts/layerwise_probe.py`。凍結 backbone，逐層 mean-pool + 線性分類器。
   dev 資料：URDU（train 擬合、val + test 共 100 句評分）與 MELD（train 擬合、val 896 句評分），
   兩者都不是 target。每個 backbone 取兩個 dev 語料 UAR 平均最高的層（平手取較低層），寫入
   `configs/train.yaml` 的 `feature_layer`。
   **結果（2026-11-28）**：EN 4、CN 5、DE 3、FR 1，已寫入 `configs/train.yaml`。
   FR 的領先在雜訊內（第 1 層 67.9、第 5 層 67.1、第 10 層 67.0；URDU 評分 100 句，1 句 ≈ 1 分），
   依事先規則仍採第 1 層。FR 表：UR 95.0 / EN 40.8 @1；第 12 層僅 60.7。逐層數字存於伺服器
   `runs_dev/layerwise/selection.json`。
2. **選 lr**：新架構下重跑 `scripts/tune_on_urdu.sh` 與 `scripts/tune_lr_on_meld.sh`，規則同前：
   score = (URDU val 平均 + MELD val) / 2。
   **結果（2026-11-30）**：score 1e-4 69.51、**3e-4 70.12**、1e-3 70.04、3e-3 61.72 → lr 3e-4。
   前三名差距在雜訊內，依規則選 3e-4（MELD 5 seeds 標準差也最小，±0.5）。新架構下 lr 1e-3 不再於 MELD
   崩塌（41.3，舊架構為 25.0）；只有 3e-3 仍崩（25.9）。
3. **已凍結 `configs/train.yaml`（2026-11-30）**：PEFT 照 [14]、feature_layer EN 4 / CN 5 / DE 3 / FR 1、
   lr 3e-4、3000 steps、patience null、class_weighted_ce false、deterministic true。
   先跑目標為德文的三個 task：`bash scripts/run_target.sh DE 5 4`（3 tasks × 6 systems × 5 seeds = 90 runs）。
4. 結果不論與論文差多少，都不回頭調整設定。

## 正式結果：目標 DE、凍結設定（[14] PEFT + feature_layer），2026-12-01，5 seeds，test UAR

| Task | B1 | B2 | Proposed | w/o SpkAdv | w/o SupCon | Upper Bound |
|---|---|---|---|---|---|---|
| EN→DE | 55.88 ± 7.7 (52.23) | 74.63 ± 5.6 (88.19) | 76.67 ± 3.9 (94.64) | 73.67 ± 6.2 (92.66) | 78.04 ± 7.8 (90.87) | 96.92 ± 1.9 (97.22) |
| CN→DE | 83.12 ± 5.3 (85.42) | 96.53 ± 2.4 (88.54) | 90.55 ± 4.5 (94.44) | 92.21 ± 2.6 (91.67) | 92.35 ± 5.6 (88.89) | 98.93 ± 1.0 (97.22) |
| FR→DE | 38.38 ± 4.1 (73.91) | 77.13 ± 6.3 (80.95) | 66.95 ± 3.8 (88.89) | 73.98 ± 1.4 (86.31) | 66.35 ± 3.8 (83.53) | 76.04 ± 2.2 (95.44) |

括號內為論文數字。

- **重現**：EN / CN backbone 的 Upper Bound 與 Baseline 1 都對上論文（舊架構時偏低 6–18 分）；
  B2 ≫ B1（多語訓練有效，+13 至 +39）。
- **未重現**：Proposed 沒有贏 B2（EN +2.0、CN −6.0、FR −10.2）；三個 proposed 變體彼此差距在 seed 雜訊內，
  SupCon / speaker 對抗的效果沒有出現。
- **異常一：FR backbone 那一列全部偏低，連 Upper Bound 都只有 76（論文 95；EN / CN backbone 為 97 / 99）。**
  最可能原因是 FR 的 feature_layer = 1：截斷在第 1 層只剩一層可微調。選層用的是凍結 backbone 的線性 probe，
  看不到微調能力；FR 選第 1 層的領先又在雜訊內。**此異常是看了 DE 結果才發現的**，任何修正都屬事後修正。
- **異常二：B2（隨機 batch）> 三個 proposed 變體（hierarchical sampler）。** 三個變體彼此相近，差異來源較可能是
  sampler 而非兩個 loss：hierarchical 讓 URDU（300 句）、CaFE（420 句）與 ESD、MELD 各佔約 1/4，小語料被重複
  60–90 次，而與 EMO-DB 最像的演出語料 ESD 從約 56% 降到約 25%。
- 分析腳本：`python scripts/analyze_target.py runs --target DE`（同 seed 配對差、整個目標語料的補充評估、來源端 val）。

### 資料稽核（2026-12-01 加入）

`python scripts/audit_data.py`：對五個 manifest 檢查數量（split × label，對照完整 4 類語料的已知數量）、
speaker、**從原始來源重新推導的標籤**（EMO-DB 檔名字元、CAMEO metadata、ESD 資料夾 + 檔案編號範圍、
URDU 資料夾 + 檔名字母、MELD CSV），以及音訊（可解碼、取樣率、長度、靜音、跨 split 的完全相同檔案）。
輸出 `data/audit/report.txt`、`problems.csv`，有問題時 exit 1。

**伺服器結果（2026-12-01）**：五個語料的數量與標籤全部通過（從原始來源重推的標籤 100% 一致；
ESD 的編號順序 Neutral / Angry / Happy / Sad / Surprise 各 350 已確認）。CN、DE、FR 完全無問題。

- **MELD**：198 句短於 0.3 s（最短 0.06 s）；25 組完全相同的音檔，多數在 test 內且部分標籤互相矛盾
  （例：test dia100_utt10 sad = dia100_utt11 neutral）；1 組跨 split（待確認是哪兩個 split）；test 有一段 305 s。
  皆為 MELD 原始發行版的特性，照論文保留不處理。MELD test 在 protocol 中完全不使用（EN 不是 target），
  只用到 train 與 val。
- **URDU**：檔名只有 29 個 speaker 編號（SF1–SF11、SM1–SM7、SM17–SM27；SM8–SM16 不存在），
  論文 / 資料集說明為 38 位。speaker 與情緒高度綁定（如 SM5 72 句 neutral、SM24 / SM25 只有 sad、SM4 只有 angry），
  speaker 對抗在 URDU 上等於部分對抗情緒；hierarchical sampler 又讓 URDU 佔每個 batch 約 1/4。
  這是「Proposed 未勝過 B2」的候選解釋之一（假設，未驗證）。原始取樣率 44.1 kHz，載入時重取樣。

### 決定（2026-12-01，在看到任何 FR / CN 目標結果之前）

使用者選擇：**主結果不動，另做敏感度分析**；**執行 sampler 診斷**。

**主結果**：`configs/train.yaml` 維持凍結（FR feature_layer = 1），照原樣跑完 9 個 task，這是事先登記的結果。

**敏感度分析：用「微調後」的 dev 表現重新選層**（規則寫在 `scripts/jobs.py`、`scripts/select_layer_finetuned.py`，
本 commit 即為事先登記）：
1. 候選層 L ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12}，四個 backbone 全部重選（不只 FR，避免只挑壞的改）。
2. 對每個 backbone X、每個 L：在 URDU（X-UR）與 MELD（X-EN，新增 dev task CN-EN / DE-EN / FR-EN）上跑
   upper_bound，seed 0、1；其他超參數全部沿用凍結值（lr 3e-4 不重調，讓這個分析只改「層」一個因素）。
3. checkpoint 照常用該語料的 val 選；score(L) = ½（URDU test UAR + MELD test UAR），各自對 seed 取平均。
   UR、EN 都不是 target，它們的 test 屬於 dev 資料。最高分者勝，平手取較低層。
4. 層數有變的 backbone，其所有 Table 2 task 以 6 系統 × 5 seeds 重跑到 `runs_sens/`，與主結果並列，
   明確標示為「因觀察到 DE 結果而做的事後敏感度分析」。FR→CN 尚未被看過，是新規則的乾淨檢驗。

**sampler 診斷**：新增只供分析的系統 `baseline2_hier`（B2 + hierarchical sampler，無 SupCon、無 speaker 對抗），
放在 protocol 的 `analysis_systems`，不計入 protocol hash（已驗證德文 90 個 run 的 hash 不變，仍為 617c5af8…）。
在 DE 的 3 個 task 上與 baseline2 一起重跑（各 5 seeds，30 runs，GPU 0–3），放 `runs_diag/`。
同一型號 GPU 上兩者才能同 seed 配對比較；主表的 B2 在 Blackwell 上，不拿來配對。

**執行（GPU 0–3，一個佇列跑完）**：
```bash
python scripts/jobs.py sampler-diag DE layer-dev target FR target CN \
    | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/batch_1201        # 30 + 144 + 90 + 90 = 354 runs
python scripts/analyze_target.py runs_diag --target DE                          # sampler 診斷
python scripts/select_layer_finetuned.py                                        # 微調後選層
python scripts/jobs.py sensitivity | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/sens
```

**進度與預估時間**：`python scripts/eta.py logs/batch_1201 --spec sampler-diag DE layer-dev target FR target CN`
（之後的批次 launcher 會存 `jobs.txt` 與 `ledger.tsv`，不需要 `--spec`）。依已完成 run 的實際耗時推算，
並列出每個輸出資料夾預計完成的時間。事前粗估（未實測）：每個 Table 2 run 約 10–20 分鐘，整批 354 個約 15–30 小時。

## 正式結果：9 個 task、凍結設定（事先登記的主結果），2026-12-02，5 seeds，test UAR

DE 在 GPU 5 / 4（Blackwell），FR、CN 在 GPU 0–3（4090）。括號內為論文數字。

| Task | B1 | B2 | Proposed | w/o SpkAdv | w/o SupCon | Upper Bound |
|---|---|---|---|---|---|---|
| EN→DE | 55.88 (52.23) | 74.63 (88.19) | 76.67 (94.64) | 73.67 (92.66) | 78.04 (90.87) | 96.92 (97.22) |
| CN→DE | 83.12 (85.42) | 96.53 (88.54) | 90.55 (94.44) | 92.21 (91.67) | 92.35 (88.89) | 98.93 (97.22) |
| FR→DE | 38.38 (73.91) | 77.13 (80.95) | 66.95 (88.89) | 73.98 (86.31) | 66.35 (83.53) | 76.04 (95.44) |
| EN→FR | 30.00 (45.83) | 60.42 (70.83) | 55.42 (77.08) | 59.17 (75.00) | 56.25 (72.92) | 88.33 (87.50) |
| CN→FR | 62.08 (72.92) | 65.83 (79.17) | 60.83 (85.42) | 62.92 (83.33) | 62.92 (79.17) | 87.50 (89.58) |
| DE→FR | 44.17 (47.92) | 58.33 (68.75) | 52.08 (75.00) | 51.67 (72.92) | 50.83 (70.83) | 79.17 (81.25) |
| EN→CN | 37.59 (58.36) | 74.30 (71.14) | 71.11 (78.07) | 74.80 (76.21) | 73.76 (73.21) | 99.34 (97.07) |
| DE→CN | 64.04 (48.79) | 67.81 (53.64) | 67.90 (73.86) | 67.73 (71.71) | 68.24 (64.93) | 98.53 (91.79) |
| FR→CN | 51.86 (50.07) | 52.23 (57.64) | 55.97 (72.93) | 55.36 (71.21) | 56.46 (67.36) | 96.47 (90.21) |
| 平均 | 51.90 (59.49) | 69.69 (73.21) | 66.39 (82.26) | 67.95 (80.11) | 67.24 (76.86) | 91.25 (91.92) |

- **重現**：Upper Bound（平均 91.3 vs 91.9）、B2 大致（69.7 vs 73.2）、多語訓練有效（B2 ≫ B1，EN 來源 +30–37）。
- **未重現**：Proposed > B2（我們平均 −3.3，論文 +9.1）。P < B2 於 6 / 9 task，打平 2 個（EN→DE、DE→CN），
  只有 FR→CN 明確較好（test +3.74、5/5；全語料 +3.48、5/5）。兩個 loss 的消融差距多在 seed 雜訊內
  （P − w/o SupCon 平均 −0.85，P − w/o SpkAdv 平均 −1.56；論文分別為 +5.40、+2.15）。
- 給教授的 LaTeX 對照表（UAR、Macro-F1 兩張，論文數字已與 PDF 逐格核對）：`reports/known_results.tex` / `.pdf`，
  2026-12-02 在伺服器上用 `python scripts/latex_table.py runs > reports/known_results.tex` 從 run.json 產生（小數 1 位，
  四捨五入）。先前由上表（小數 2 位）產生的預覽有 7 格差 0.1（尾數剛好是 5 的格子），已改用此版。
  **粗體 = 復現高於論文**（依印出的小數 1 位比較，相同不加粗；論文列不加粗），使用者 2026-12-02 指定。
  伺服器上重產過這個檔之後要 pull，先 `git checkout -- reports/known_results.tex`。
  敏感度分析：`python scripts/latex_table.py runs_sens --setting "fine-tuned layer selection, post hoc" > reports/table_sens.tex`。

### sampler 診斷結果（2026-12-02，`runs_diag/`，GPU 0–3，同 seed 配對）

B2hier − B2，全目標語料（339 句）/ test（38 句）：EN→DE +3.06（4/5）/ +7.57（5/5）；CN→DE +1.75 / +1.02；
FR→DE −1.84（n.s.）/ −12.21（0/5）。**hierarchical sampler 單獨使用為中性到略有幫助，不是 Proposed < B2 的原因**；
問題在 SupCon 與 speaker 對抗兩個 loss（在我們的實作與超參數下沒有幫助）。38 句 test 的差距可與全語料相反
（FR→DE），判讀以全語料為主。同設定 B2 在 Blackwell（主表）與 4090（診斷）上差 2–3 分（74.63 / 76.82、
96.53 / 94.50、77.13 / 80.28），與 seed 變異同量級。

### 微調選層結果（2026-12-02，`runs_dev_layer/selection_finetuned.json`）

| Backbone | 凍結 probe 選 | 微調選 | score（選中層 vs 原層） |
|---|---|---|---|
| EN | 4 | 5 | 68.98 vs 68.37（第 2–8 層都約 68，雜訊內） |
| CN | 5 | 8 | 71.08 vs 68.26 |
| DE | 3 | 8 | 67.96 vs 66.24 |
| FR | 1 | 4 | 67.60 vs **62.58** |

**第 1 層在微調 dev 實驗中對每個 backbone 都是最差或接近最差**（EN 61.66、CN 61.26、DE 64.00、FR 62.58），
第 12 層也偏低（EN 60.30）。FR 第 1 層的問題因此有了只靠 dev 資料的證據。四個 backbone 都改變 →
依事先規則，9 個 task 全部重跑：`python scripts/jobs.py sensitivity | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/sens`
（270 runs，`runs_sens/`，全部在 4090 上）。sensitivity job 傳入完整的層數 mapping
（`'feature_layer={EN: 5, CN: 8, DE: 8, FR: 4}'`），讓所有 run 的超參數 hash 相同；每個 task 仍只用自己來源 backbone 的層。

### 與論文差距的結構（2026-12-02，事後分析，不據此改設定）

我們 − 論文（UAR）各欄平均：B1 −7.6、B2 −3.5、P −15.9、w/o SpkAdv −12.2、w/o SupCLR −9.6、UB −0.7。
三種來源：(1) FR 第 1 層只在訓練資料少時出問題（UB→DE 266 句 76 vs 95；B1 CaFE 420 句 38 vs 74；
B2→DE 2 萬句 77 vs 81、UB→CN 11,200 句 96.5 vs 90.2 都正常），等敏感度分析驗證；(2) 單一來源（B1）遷移不穩，
加上 DE / FR test 只有 38 / 42 句；(3) Proposed 系列 9/9 task 偏低，加越多論文元件差越多（兩個 loss 的實作 / 設定）。

**B1（只用 MELD）的 confusion matrix**（整個目標語料、5 seeds 合計；MELD 4 類 train：neutral 57%、happy 21%、angry 13%、sad 8%）：

| 目標 | recall neu / hap / ang / sad | 預測比例 neu / hap / ang / sad | UAR（由矩陣算） | test UAR | 論文 |
|---|---|---|---|---|---|
| DE（EMO-DB 339） | 67 / 16 / 61 / 73 | 43 / 7 / 25 / 25 | ≈54 | 55.88 | 52.23 |
| FR（CaFE 504） | 49 / 19 / 38 / 51 | 42 / 13 / 13 / 31 | ≈39 | 30.00 | 45.83 |
| CN（ESD 14,000） | 71 / 5 / 14 / 62 | 64 / 5 / 6 / 25 | ≈38 | 37.59 | 58.36 |

- happy 在三個語料都幾乎認不出來（大多判成 neutral）；演出語料的 neutral 有 27–48% 被判成 sad；
  angry 只有 EMO-DB（很激烈）認得出來，ESD 的 angry 81% 判成 neutral。EN→DE 與 EN→CN 的差距主要在 angry。
- EN→FR 的 42 句 test（30.0）比整個 CaFE（≈39）低約 9 分，與論文的差距大多是 test 雜訊；EN→CN 的 −20 是真的。
- **論文應為單次 run**（2026-12-03）：目標 FR 的 18 個 UAR 全是 100/48 ≈ 2.083 的整數倍，正是 42 句 test
  （12 / 12 / 12 / 6）跑一次的結果；5 seeds 平均 18 格都落在這些值的機率約 2.6e-13。論文 FR 三個 task 的
  P − B2 都是 +6.25（test 上多對 2–3 句），在我們的 seed 雜訊內（FR 目標 P 的標準差 3–6）。CN 目標（test 1,400 句）
  論文的 P − B2 為 +6.9 / +20.2 / +15.3，我們是 −3.2 / +0.1 / +3.7，這部分不是雜訊能解釋的。
- 同樣只用 EMO-DB 266 句訓練，EN（第 4 層）/ CN（第 5 層）的 Upper Bound 為 96.9 / 98.9，FR（第 1 層）為 76.0：
  資料少本身不是問題，是截得太淺加上資料少。
- MELD 自己的 test（dev 資料；`runs_dev_layer/EN-EN/upper_bound_seed*_L4`，與 B1 EN 同設定，2 seeds）：
  recall neu / hap / ang / sad = 75 / 29 / 47 / 24（UAR ≈44），預測比例 63 / 14 / 16 / 7。
  → **happy 在 MELD 上就學不好**（一半判成 neutral），是來源端的問題；**sad 是換語料後的偏移**：MELD 上很少預測（7%），
  到演出語料變成 25–31%，neutral 判成 sad 從 MELD 的 5% 變成 27–48%；angry 的遷移取決於目標語料的 angry 有多激烈
  （MELD 47 → EMO-DB 61、ESD 14）。若要處理 MELD 的類別不平衡，只能在 dev（MELD val）上事先定規則檢查，結果放敏感度分析。

### 敏感度分析批次（2026-12-02）

`logs/sens` 的 ledger 有 540 筆結束紀錄（270 個 job 跑了兩次）：成功 24、失敗 516，四張 4090 都有失敗。
原因是 CUDA out of memory：job 一開始時，同一張卡上已有另一個 process（PID 4118366）佔了 16.7 GB，
我們的 job 當時用 6.8 GB。`CUDA_DEVICE_ORDER` 為 PCI_BUS_ID，設定正確。使用者打算改用 GPU 5（Blackwell）。
- 重跑前先確認沒有殘留的 `xlser.train` process，也確認 GPU 上其他 process 是誰的（`nvidia-smi`、`ps -o user,pid,etime,args -p <PID>`）。
- 工具（2026-12-02）：`jobs.py --missing` 只列出還沒有 run.json 的 job；`launch.py --gpus 5 5 5` 可在同一張卡上
  同時跑多個 job（舊版遇到重複的 GPU id 會追蹤不到 job，已修正）；`run.json` 與 `train.log` 會記錄 GPU 型號（`device_name`）。
- 換到 Blackwell 就整批 270 個都重跑（包含已成功的 24 個，它們在 4090 上），讓敏感度分析的 run 都在同一種 GPU 上；
  FR / CN 目標的主結果在 4090 上，比較時另有約 2–3 分的 GPU 型號差異。
- 實際（2026-12-03）：4090 空出來後用 `jobs.py sensitivity --missing` 在 GPU 0–3 補跑 247 個，全部成功；
  270 個敏感度 run 都在 4090 上。

### 敏感度分析結果（2026-12-04，`runs_sens/`，層數 EN 5 / CN 8 / DE 8 / FR 4，5 seeds，test UAR）

`python scripts/compare_runs.py runs runs_sens`（`--metric f1` 看 F1）逐格並排。各欄平均，主結果 → 敏感度（論文）：
B1 51.9 → 58.8（59.5）、B2 69.7 → 75.8（73.2）、P 66.4 → 68.9（82.3）、w/o SpkAdv 67.9 → 70.9（80.1）、
w/o SupCLR 67.2 → 73.6（76.9）、UB 91.2 → 94.0（91.9）。

- **baseline 與 Upper Bound 換層後都重現**（平均對上或超過論文）。FR backbone 一列大幅改善：FR→DE 的 B1
  38.4 → 59.7、UB 76.0 → 86.5；但事先寫的預測「FR→DE UB ≥ 90」**沒有達到**（論文 95.4）。
- **核心主張仍未重現，與層數無關**：P − B2 九個 task 全為負（−0.7 至 −29.9，平均 −6.9；論文 +9.1），
  排除 DE→CN 仍為 −4.0。相對 B2：只加 SupCon −4.9、只加 SpkAdv −2.2（論文 +6.9 / +3.7），
  論文中貢獻最大的 SupCon 在我們這裡傷害最大 → 優先查 SupCon 的實作（projection head、τ、權重）。
- **新異常：DE→CN 的 Proposed 42.8 ± 24.4**（F1 33.5 ± 32.1），部分 seed 崩潰；只加一個 loss 時正常（65.6 / 74.1）。
- **崩潰診斷（2026-12-04）**：Proposed 5 個 seed 中 s0、s2、s4 崩潰：目標 test 25.0、100% 猜同一類；
  **訓練語言 val 從第 100–400 步起就是 25**，結束時 ce 1.39 = ln 4、supcon 3.56 = ln 35、grad 0.4–0.8。
  這是「所有特徵縮成同一點」的值：三個 loss 的梯度在該點互相抵消，卡住出不來。是**訓練本身崩潰**，
  只看來源端就偵測得到；B2、只開 SupCon、只開 SpkAdv 的 15 個 run 都正常。
- **公式核對**：SupCon（論文式 5–8）、SpkAdv（式 9–10）、總 loss（式 12）與實作逐項一致，論文也直接用 h、
  沒有 projection head。論文 3.3 節只給 λ 2.5、α 1.0、β 0.3、sampler 3 × 4 × 3；**τ 與 GRL 係數 / 排程沒寫**
  （我們用 τ 0.07、GRL 從第 1 步固定 1.0）。

### GRL 暖身（2026-12-04，事後分析，`runs_grl/`）

使用者決定先讓 SpkAdv 從 0 開始。`grl_schedule: dann`（`xlser/train.py` 的 `grl_factor`）：GRL 係數
= grl_coeff × (2 / (1 + e^(−10p)) − 1)，p = step / max_steps（DANN 的做法；第 300 步 0.46、第 1000 步 0.93），
speaker 分類器本身從頭照常學習。預設仍為 constant，`configs/train.yaml` 不變，主結果與敏感度分析不受影響。
- `python scripts/jobs.py grl-warmup`：proposed 與 proposed_no_supcon、敏感度層數（EN 5 / CN 8 / DE 8 / FR 4）、
  9 task × 5 seeds = 90 runs → `runs_grl/`；`--task DE-CN` 只跑 DE→CN（10 runs）先確認崩潰是否消失。
- 判讀（看結果前定）：「修好崩潰」只看來源端（沒有 run 的訓練語言 val 停在 30 以下）；
  目標語言結果與 `runs_sens` 並列報告（`compare_runs.py runs_sens runs_grl`），不據此改主表。
  補充（DE→CN 10 個 run 跑完、尚未看任何輸出時寫下）：「停在 30 以下」包含兩種，兩種都要是 0 才算修好：
  `!` best val ≤ 30（從頭就沒學起來，`runs_sens` 的 s0 / s2 / s4 即此型：25.0 / 25.0 / 29.6）；
  `L` best val > 30 但結束時 val ≤ 30（GRL 變強後才崩，選到的 checkpoint 在崩潰之前，會把崩潰藏起來）。
  `python scripts/seed_check.py runs_grl --task DE-CN` 逐 seed 列出並計數。
- 若 SupCon 仍是傷害最大的元件，下一個候選是 τ（論文沒寫）。
- **DE→CN 結果（2026-12-04，5 seeds）：崩潰修好了。** `!` 0 / 10、`L` 0 / 10（Proposed 原本 3 / 5 崩潰）。
  Proposed 選中的 checkpoint 在第 1100–2400 步，當時 GRL 係數 0.95–1.00；所以不是「選到 GRL 還沒變強時的模型」。
  訓練結束時 val 65–75，GRL = 1 時也沒有再崩。
  目標（只並列報告）：Proposed 42.8 ± 24.4 → 68.2 ± 3.0。原本沒崩的 s1 / s3 為 67.8 / 71.3 → 67.1 / 68.5，
  水準不變，暖身只是去掉崩潰。w/o SupCon 74.2 → 72.9（雜訊內）。P − B2（B2 72.7，來自 runs_sens）= −4.4，
  同 seed 4 / 5 為負（論文 +20.2；我們的 B2 比論文高 19，P 比論文低 5.6）。
- 來源端（訓練語言 val，不是目標資料）也看得到 SupCon 的問題。加上 SupCon 會降低訓練語言 val：
  - w/o SupCon → Proposed：77.9 → 72.5，同 seed 4 / 5 降。
  - B2 → w/o SpkAdv：76.0 → 74.3，方向不一致。
  所以檢查 SupCon（τ 等）可以只用來源端證據。
- 下一步：其餘 8 個 task（80 runs）`python scripts/jobs.py grl-warmup --missing | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/grl`；
  比較 `python scripts/compare_runs.py runs_sens runs_sens+runs_grl`（`a+b` 是疊加：b 有的格子取代 a 的，
  B1 / B2 / w/o SpkAdv / UB 沒有 speaker 對抗，不受 GRL 排程影響，直接沿用 runs_sens；stderr 會列出被取代的格子、
  它們與原格子差在哪些超參數、各資料夾的 GPU 型號）；LaTeX 表 `latex_table.py runs_sens+runs_grl --setting ...`。

- **9 個 task 結果（2026-12-06，90 runs，全在 4090）：崩潰全部修好。** `!` 0 / 90、`L` 0 / 90。
  `compare_runs.py runs_sens runs_sens+runs_grl` 的 UAR 平均：
  - Proposed 68.9 → 71.1（+2.2）。其中 DE→CN 的 +25.4 是去掉了崩潰；其餘 8 個 task 變化 −4.6 至 +3.1（平均 −0.7），在 seed 雜訊內。
  - w/o SupCLR 73.6 → 73.2，不變。
  - **P − B2 仍為負**：9 個 task 平均 −4.7，8 / 9 為負，只有 EN→CN +0.8（論文 +9.1）。F1 也一樣（−4.3）。
  - 相對 B2 75.8：只加 SpkAdv（暖身）−2.6，只加 SupCon −4.9，兩個都加 −4.7。SupCon 仍是傷害最大的元件。
  - 結論：GRL 暖身只解決崩潰，不改變「Proposed 未勝過 B2」。公式已核對無誤（見下節），下一個候選仍是 τ，只能用來源端 / dev 證據選。

### loss 核對（2026-12-06）

使用者懷疑 loss 算錯。用論文式 (5)–(8) 逐項寫成迴圈當參考版本，在相同輸入上比對兩份分開寫的實作：
- 本 repo 的 `xlser/losses.py`。
- 使用者碩論 repo（`ouoouoouoouo/master-degree`）`contrastive/xclap.py` 的 `supcon_loss`，它的 `--loss supcon` 也是 Mi 等人的方法。

結果（float64）：
- 論文的 batch（3 × 4 × 3、τ 0.07、|h| 約 10）和碩論的 batch（2 × 4 × 16）都測過，兩份實作與參考版本的差都在 2e-15 以內。
- 本 repo 的梯度與參考版本相同。
- 兩份 GRL 都把梯度剛好乘上 −係數，speaker 分類器自己的梯度不變。
- 全部特徵重疊時 SupCon = ln(n − 1)：論文的 batch 為 ln 35 = 3.555，碩論的 batch 為 ln 127 = 4.844，即 runs 裡看到的崩潰值。
- 式 (10) 是 speaker 的 CE，式 (12) 的組合見 `xlser/train.py`。

**公式沒有算錯。** 與論文的差距要從論文沒寫的設定（τ、GRL 排程）或論文結果本身找。
對應測試在 `tests/test_losses.py`：論文設定下的式 (8) 與梯度、崩潰值、GRL 梯度。

「拿另一個方法（如碩論的 xclap）在同資料比，若它比 Proposed 好就是 loss 錯」不能當正確性檢驗：
- 方法本來就可能輸給另一個方法。
- 只差 loss 的對照已經有了：同一份程式碼的 B2 vs Proposed。
- 碩論 repo 也有同樣的對照：`ce_n64` vs `supcon_n64`，兩者 batch、seed 完全相同，但設定不同（WavLM-Large、IEMOCAP + 泰文）。

### xclap 對 Mi 等人（2026-12-06，方法比較，看到任何 xclap 結果之前登記）

使用者想在論文的資料、切分上，拿自己碩論的方法 xclap（`ouoouoouoouo/master-degree` 的 `contrastive/xclap.py`）
跟 Mi 等人的方法比。這是方法比較，**不是** loss 正確性的檢驗：公式已另外核對過。

**系統 `xclap`**（`protocol.yaml` 的 `analysis_systems`，不計入 protocol hash，仍為 617c5af8…）：
- 訓練語言、hierarchical sampler 與 Proposed 相同，同 seed 時 batch 完全一樣。
- loss 只有 xclap，沒有 CE、SupCon、SpkAdv。
- **loss**（`xlser/losses.py` 的 `xclap_loss`）：
  - 範圍：batch 內所有「兩句來自不同語言」的配對，同語言配對不進 loss（碩論預設 intra 0）。
  - 公式：KL(T(M) ‖ softmax(s · cos))；T(M) 是情緒相同矩陣的列 softmax（碩論預設 `--target-dist softmax`）。
  - 溫度：每個訓練語言一個可學的 scale，初始 1/0.07，夾在 [1, 100]。
  - 只有兩種語言、兩邊句數相同時，等於碩論的 xclap_loss，差 < 1e-12（`tests/test_losses.py`）。
- **head**：同一個 pooled h 後接 Linear(768, 768)–ReLU–Linear(768, 256)，再 L2 normalize（碩論預設 `--proj mlp --dim 256`）。
- **分類**：最近類別中心（cosine），沒有 CE head。
  - 類別中心：每個（訓練語言, 類別）每個 seed 固定抽最多 50 句訓練資料；每個語言各自取平均，再對語言平均，最後 normalize。
  - checkpoint 選擇（訓練語言 val 平均 UAR，每 100 步）和最後的目標評估都用它。目標資料在最後評估之前完全不碰（端到端測試有驗）。
- **其他全部與 `runs_sens` / `runs_grl` 相同**：層數 EN 5 / CN 8 / DE 8 / FR 4、PEFT、所有可訓練參數 lr 3e-4、3000 步、batch 36、grad clip 5。
- **與碩論模型的差別**：
  - 碩論用 WavLM-Large 全微調、加權層和；這裡用各來源語言的 wav2vec 2.0 Base + PEFT，取截斷後最後一層。
  - 碩論 lr 為 2e-5 / 1e-3；這裡全部 3e-4。
  - 碩論每步 2 × 4 × 16 = 128 句；這裡 3 × 4 × 3 = 36 句。
  - 碩論報最後一個 epoch；這裡用訓練語言 val 選 checkpoint。
  - 比的是 loss 與 head，backbone 固定。
- **跑法**（45 runs，GPU 0–3）：`python scripts/jobs.py xclap | python scripts/launch.py --gpus 0 1 2 3 --logdir logs/xclap` → `runs_xclap/`。
- **判讀（事先固定）**：
  1. 先檢查崩潰：`seed_check.py runs_xclap --task T`。崩了就照實報告，不調參。
  2. 再比較：`python scripts/system_table.py runs_sens+runs_grl+runs_xclap --systems baseline2 proposed proposed_no_supcon proposed_no_spk xclap --diff xclap-proposed xclap-baseline2`，test UAR、`--metric f1`、`--on all`（整個目標語料，DE / FR 的 test 只有 38 / 42 句）都報。
  3. Proposed 用 `runs_grl` 的（GRL 暖身，不崩潰的版本）。
  4. 報每個 task 的 mean ± std、同 seed 配對差、平均、幾個 task 較高。
  5. 誰高只代表這個設定下兩種方法的比較，不代表 Mi 的 loss 實作對或錯。xclap 的任何設定都不依目標結果調整。
  6. GPU：比較對象 `runs_sens` / `runs_grl` 都在 4090。xclap 若在 Blackwell（GPU 4 / 5）上跑，同 seed 配對不成立：
     不同型號 GPU 上同 seed 的結果不同，同設定的 B2 曾差 2–3 分。這種情況以各系統的平均 ± 標準差為主，配對差只供參考。
     `system_table.py` 的 note 會列出每個資料夾的 GPU。
- **結果（2026-12-07，45 runs）**：xclap 跑在 GPU 4 / 5（Blackwell），比較對象在 4090，依規則 6 以平均為主。
  崩潰 `!` 0 / 45、`L` 0 / 45。9 個 task 平均：

  | | B2 | Proposed（GRL 暖身） | w/o SupCLR | w/o SpkAdv | xclap |
  |---|---|---|---|---|---|
  | test UAR | 75.8 | 71.1 | 73.2 | 70.9 | 75.8 |
  | test F1 | 74.2 | 69.9 | 71.9 | 69.8 | 74.9 |
  | 全語料 UAR | 75.5 | 73.2 | 75.2 | 73.2 | 75.8 |

  - **xclap ≈ B2**：test UAR 平均 −0.0（6 / 9 個 task 較高），全語料 +0.3（5 / 9）。
    test 上輸最多的 CN→FR、DE→FR（−6.3 / −6.2）在全語料只差 −2.8 / −0.2，多半是 42 句 test 的雜訊。
  - **xclap > Proposed**：test UAR +4.7（9 / 9 個 task 的平均都較高），F1 +5.0，全語料 +2.6（8 / 9）。
  - GPU 型號不同：逐 task ±2–3 分可能來自 GPU（同設定 B2 曾差 2–3 分），9 個 task 的平均受影響較小。
  - 判讀：xclap 不含 CE，對比 loss 作用在投影頭、溫度可學、只用跨語言配對，表現與只有 CE 的 B2 一樣。
    Proposed 把 SupCon 直接加在 CE 用的 h 上（τ 0.07）、再加 SpkAdv，才變差。公式已核對，所以不是 loss 算錯，
    而是 Mi 方法的元件在我們的設定下沒有幫助。
  - 可能的差別：projection head、τ、只用跨語言配對。這些都是看了目標結果之後的假設，
    要驗證必須先定規則，而且只能用來源端 / dev 證據判斷。
- **4090 重跑（2026-12-07 登記，看到 4090 結果之前）**：GPU 0–3 空出來了，xclap 45 runs 在 4090 上以同 seed、同設定重跑，
  讓同 seed 配對成立。
  - 先 `mv runs_xclap runs_xclap_blackwell`，4090 版本寫進 `runs_xclap`。上面「判讀」的指令不用改。
  - **以 4090 版本為主要結果**，判讀規則 1–5 不變。不論哪一版數字較好，都以 4090 版本為準。
  - Blackwell 版本留在 `runs_xclap_blackwell`，只用來看 GPU 型號造成多大的差異：比較兩版逐 task 的平均。
- **4090 結果（2026-12-07，主要結果）**：崩潰計數沒有貼上來，待補。
  每個 task 的平均 ≥ 65、標準差 ≤ 5.6，不可能有 seed 掉到 25；但規則看的是來源端，所以仍待補。

  | | B2 | Proposed（GRL 暖身） | w/o SupCLR | w/o SpkAdv | xclap |
  |---|---|---|---|---|---|
  | test UAR | 75.8 | 71.1 | 73.2 | 70.9 | 75.7 |
  | test F1 | 74.2 | 69.9 | 71.9 | 69.8 | 75.2 |
  | 全語料 UAR | 75.5 | 73.2 | 75.2 | 73.2 | 75.6 |

  同 seed 配對（同型號 GPU，配對成立）：
  - **xclap − Proposed**：test UAR +4.6（8 / 9 個 task 較高）、F1 +5.3（8 / 9）、全語料 +2.4（7 / 9）。
    唯一輸的是 EN→CN（test −2.2、0 / 5 seed；全語料 −2.1、0 / 5），它也是 Proposed 唯一贏 B2 的 task。
  - **xclap − B2**：test UAR −0.1（5 / 9）、F1 +1.0（6 / 9）、全語料 +0.1（5 / 9）：打平，逐 task 有正有負。
  - seed 間標準差（test UAR，9 個 task 平均）：xclap 3.1、B2 3.6、Proposed 4.9。
  - GPU 型號：xclap 的 9 個 task 平均，Blackwell 75.8、4090 75.7；逐 task 差 −3.5 至 +2.9。
    單一 task 3 分左右的差在 GPU 型號 / seed 變異範圍內，平均很穩。Blackwell 版的兩個結論在 4090 上都重現。
  - **結論**：在論文的資料、切分、batch、backbone 下，xclap 與只用 CE 的 B2 打平，比復現的 Proposed 高。
    差距來自 Proposed 低於 B2，不是 xclap 高於 B2。比的是復現的 Proposed（71.1），不是論文報告的 82.3。
- **簡報用 LaTeX 表（2026-12-10）**：`reports/table_xclap.tex` / `.pdf`。
  - 格式同 `known_results.tex`，多一欄 xclap (ours)，Paper 列該欄為「–」，粗體規則不變（xclap 沒有論文數字，不加粗）。
  - 數字是敏感度設定：B1 / B2 / w/o SpkAdv / UB 來自 `runs_sens`，P / w/o SupCLR 來自 `runs_grl`，xclap 來自 `runs_xclap`（4090），註腳寫明設定。
  - 主結果表（凍結層數、GRL 固定 1）跟 xclap 不是同一設定，不能直接加一欄。
  - 本機版由 `reports/table_xclap_summary.json`（伺服器印出的值，Avg. 用 run.json 算的平均）產生。
  - 在伺服器上可從 run.json 重產（數字應相同，只有來源註解不同）：
    `python scripts/latex_table.py runs_sens+runs_grl+runs_xclap --extra xclap --setting "fine-tuned layers, GRL warm-up; post hoc" --note '...' > reports/table_xclap.tex`。
    `--note` 的內容見 .tex 註腳第一行。
- **待辦（2026-12-09，使用者決定延後）**：碩論完整模型在論文資料上的比較。
  - 完整模型是 WavLM-Large 全微調、所有層加權和、每步 128 句、lr 2e-5 / 1e-3。
  - 做法：在本 repo 加一個 WavLM-Large backbone，資料、切分、評估都沿用。為了公平，B2、Proposed 也要用同一個 backbone 重跑，約 135 runs。
  - 一個 run 峰值約 27 GB，4090 可能放不下。

  先做 τ 分析。

### 逐項排除「Proposed < B2」的原因（2026-12-09 起）

**已排除**：
- loss 公式：逐項參考版本，加碩論 repo 的獨立實作。
- GRL 梯度。
- λ 用的語言標籤。
- 資料與標籤：稽核。
- hierarchical sampler：sampler 診斷。
- 截斷層：敏感度分析。
- GRL 從第 1 步全強度：暖身。
- GPU 型號 / seed。
- SupCon 溫度 τ：τ 分析（2026-12-11，結果見下）。

論文有給、照做的設定（α、β、λ、sampler、backbone、PEFT 種類、線性分類器、SupCon 用 h）不列為候選。

**跳過（2026-12-11，使用者選擇）**：GRL 強度、speaker 分類器 hidden / dropout（256 / 0.1）。兩項都只影響 SpkAdv：
- 整個目標語料上 SpkAdv 幾乎不傷：w/o SupCon − B2 = −0.3（test −2.6）；Proposed 與 w/o SpkAdv 都是 73.2。差距幾乎都來自 SupCon。
  這個判斷用到目標語料的結果，只用來決定接下來查什麼，不改任何數字。
- 沒有乾淨的選值依據：URDU 是 9 個 task 的 non-target 訓練語言（train 300 句、val 20 句），不能當 zero-shot 的選值依據；
  訓練語言 val 的說話者與 train 相同，看不到 speaker 對抗的好處，大概只會選最弱的係數。

**待查**（論文沒寫、我們自己定的）：
1. lr / 步數（3e-4 / 3000，在 dev 上用只有 CE 的 upper_bound 選的）。已登記，見下方「lr / 步數分析」。

每一項都在跑之前寫好規則，只用訓練語言端或 dev 證據選值。目標語言結果並列報告，主表與 `configs/train.yaml` 不動。

**選值按目標語言分開（2026-12-11 起）**：目標 T 的值只用 X→T 這三個 task 的 run 選，它們的訓練與 val 都不含 T。
9 個 task 合在一起選會讓 T 間接參與：例如 X→FR 的訓練語言 val 含德文，會影響德文目標 task 用的值。

### τ 分析（2026-12-09 登記，看到任何 τ 結果之前）

1. **掃 τ**：
   - 系統：`proposed_no_spk`（CE + SupCon，hierarchical sampler，沒有 SpkAdv），只有 τ 一個變因。
   - τ ∈ {0.1, 0.2, 0.5}；τ 0.07 直接用 `runs_sens` 的。其餘設定與 `runs_sens` 完全相同（`select_tau.py` 會檢查）。
   - 9 task × 5 seeds × 3 = 135 runs，GPU 0–3（4090）。
   - 指令：`python scripts/jobs.py tau-sweep | python scripts/launch.py --gpus 0 1 2 3 --need-gb 12 --logdir logs/tau`
     → `runs_tau0.1/`、`runs_tau0.2/`、`runs_tau0.5/`。
2. **選 τ**：`python scripts/select_tau.py`。
   - 選 45 個 run 的訓練語言 val UAR（`best_val_mean_uar`，就是選 checkpoint 的分數）平均最高的 τ，9 個 task 共用同一個 τ。
   - 平手取較小的 τ。資料不齊時不寫檔。
   - 目標語言數字（test、整個語料，旁邊列 B2）照印，但不參與選擇。
   - 結果寫進 `runs_tau_selection.json`。
3. **選中的 τ 不是 0.07 時**：完整的 `proposed`（GRL 暖身）改用該 τ 重跑，45 runs →
   `runs_tau_proposed/`（`python scripts/jobs.py tau-proposed | python scripts/launch.py --gpus 0 1 2 3 --need-gb 12 --logdir logs/tau_p`）。
   選中 0.07 就不用跑，τ 直接算排除。
4. **判讀（現在就固定）**：
   - 比法：`system_table.py runs_sens+runs_tau<τ> --systems baseline2 proposed_no_spk --diff proposed_no_spk-baseline2`，
     test、`--on all`、`--on val` 都看，全在 4090，同 seed 配對成立。
   - **τ 算是原因**：選中的 τ 下，w/o SpkAdv − B2 的 9 個 task 平均在 test UAR 和整個目標語料上都 ≥ 0，也就是 SupCon 不再拖累。
     這時再報告第 3 步的 P − B2，與 τ 0.07（`runs_sens+runs_grl`）並列。
   - **否則 τ 算排除**，下一項查 GRL 強度。

**結果（2026-12-11，135 runs，全在 4090）：τ 排除。**
- 選值（訓練語言 val，45 runs 平均）：τ 0.07 79.82、0.1 79.63、0.2 79.94、**0.5 80.47** → 選 0.5。差距只有 0.5–0.8，照規則取最高。
- 選中的 τ 0.5 下，w/o SpkAdv − B2 的 9 個 task 平均：test −2.39、整個目標語料 −1.18，兩者都 < 0 → 依規則 τ 排除。
- 只並列報告（不參與判讀）：

  | w/o SpkAdv − B2 | τ 0.07 | 0.1 | 0.2 | 0.5 |
  |---|---|---|---|---|
  | test | −4.87 | −2.66 | −3.62 | −2.39 |
  | 整個目標語料 | −2.30 | −1.20 | −1.39 | −1.18 |

  - τ 調大有一點幫助，但不管哪個 τ，SupCon 都還是比 B2 低。
  - 整個語料上 τ 0.5 比 0.07 平均 +1.1（6 / 9 個 task 較高），其中 DE→CN 一個 task 就 +6.6；去掉它只有 +0.5。
  - τ 0.5 下輸最多的是法文目標（整個語料 EN→FR −1.1、CN→FR −2.9、DE→FR −3.6）。
- 崩潰檢查：貼上來的部分（τ 0.5 的三個 *→CN task）都是 0 / 5，其餘待確認。
- 第 3 步照登記執行（條件是選中的 τ ≠ 0.07，與判讀無關）：`runs_tau_proposed/`。τ 已排除，這一步的 P − B2 只並列報告。
- 補記（2026-12-11，看過結果後）：登記的規則把 9 個 task 合選，德文等目標語言會經由其他 task 的訓練語言 val 間接參與。
  按目標語言分開重算（用 select_tau.py 印出的逐 task 平均）：DE 選 0.5、FR 選 0.07、CN 選 0.5；
  w/o SpkAdv − B2 = test −2.6、整個目標語料 −1.1，仍 < 0，結論不變。

### lr / 步數分析（2026-12-11 登記，看到任何 lr 結果之前）

要回答：lr 3e-4、3000 步是在 dev 上用只有 CE 的 upper_bound 選的。SupCon 拖累 B2，是不是因為這組設定不適合加了 SupCon 的訓練？

1. **掃 lr**：
   - 系統：`proposed_no_spk`（CE + SupCon）與 `baseline2`，用同一套規則各自選 lr。只調 SupCon 那邊的話，好處可能只是「調過 lr」。
   - lr ∈ {1e-4, 1e-3}。3e-4 不重跑：B2 用 `runs_sens`；proposed_no_spk 用 `runs_tau0.5`（DE、CN 目標）與 `runs_sens`（FR 目標）。
   - τ：proposed_no_spk 用按目標語言選出的值 DE 0.5、FR 0.07、CN 0.5（`jobs.py` 的 `LR_TAU`）。
     產生 job 時會從 τ 掃描的 run 用同一條規則重算，跟登記值對不上就不產生任何 job。
   - 其他設定與 `runs_sens` 相同：層數 EN 5 / CN 8 / DE 8 / FR 4、3000 步、warmup 100、cosine。
   - 2 系統 × 2 lr × 9 task × 5 seeds = 180 runs，GPU 0–3（4090），同 seed 配對成立。
   - 指令：`python scripts/jobs.py lr-sweep | python scripts/launch.py --gpus 0 1 2 3 --need-gb 12 --logdir logs/lr`
     → `runs_lr1e-4/`、`runs_lr1e-3/`。
2. **選 lr**：`python scripts/select_lr.py`。
   - 每個系統、每個目標語言 T 各自選：X→T 三個 task、15 個 run 的訓練語言 val UAR（`best_val_mean_uar`）平均最高的 lr。
   - 平手取 3e-4，其次取較小的 lr。資料不齊、lr 或 τ 對不上、或除了 lr 還有別的超參數不同，都不寫檔。
   - 每個 lr 下兩個系統的目標語言數字（test、整個語料）照印，不參與選擇。
   - 結果寫進 `runs_lr_selection.json`。
3. **判讀（現在就固定）**：
   - 兩個系統都用各自選中的 lr 時，w/o SpkAdv − B2 的 9 個 task 平均在 test UAR 和整個目標語料上都 ≥ 0 → **lr 算原因之一**。
     這時用 proposed_no_spk 選中的 lr 與 τ 跑完整的 `proposed`（GRL 暖身），45 runs →
     `runs_lr_proposed/`（`python scripts/jobs.py lr-proposed | python scripts/launch.py --gpus 0 1 2 3 --need-gb 12 --logdir logs/lr_p`），
     與之前的 P − B2 並列報告。
   - **否則 lr 排除**，`jobs.py lr-proposed` 不產生 job。
   - 崩潰照常用 `seed_check.py runs_lr1e-4 --task T`（及 `runs_lr1e-3`）檢查，只報告，不改判讀。
4. **步數**：固定 3000，不另外掃。只看來源端：每個系統在選中 lr 下的 45 個 run 中，
   若超過一半的 best_step ≥ 2700（最後 10%），代表 3000 步可能不夠，步數列為下一項。`select_lr.py` 會印出比例。

## GPU 使用（2026-12-01 更新）

- **之後使用 GPU 0、1、2、3（4 × RTX 4090 24GB）**：`--gpus 0 1 2 3` / `bash scripts/run_target.sh FR 0 1 2 3`。
  記憶體足夠（截斷在 ≤5 層；math SDPA 訓練時 attention 約多 1GB）。務必 `export CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- 目標 DE 的 90 個 run 是在 GPU 5 / 4（Blackwell）上跑的。確定性只保證同一型號 GPU 可重現；
  若之後重跑 DE（例如修正 FR 層數後），整列改在 0–3 上跑，讓同一張表的 run 都在同型號 GPU 上。
- GPU 確定性已在 4090 上驗證過（同 seed 兩次 ce / grad norm 完全相同）。
- **排隊（2026-12-06）**：卡被別人佔滿時，`launch.py` 可以等。
  - `--wait-minutes M`：每張卡要先連續 M 分鐘閒置（使用 ≤ `--idle-gb`，預設 2 GB，即沒有別人的 job），才放第一個 job；
    別人 job 之間的短暫空檔不算。各張卡各自開放。
  - `--need-gb X`：之後每次在那張卡上開 job，都要有 X GB 空閒，同一張卡兩次開始至少隔 `--start-gap`（90 秒）。
  - launcher 會自動設 `CUDA_DEVICE_ORDER=PCI_BUS_ID`（已設定就不動），GPU 編號與 nvidia-smi 一致。
  - 等待中每 10 分鐘印一行狀態。例：`--gpus 4 4 5 5 5 --wait-minutes 10 --need-gb 12`。
