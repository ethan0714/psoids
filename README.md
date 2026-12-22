# 基於粒子群最佳化客戶端選擇之聯邦學習網路入侵偵測系統

**PSO-Optimized Client Selection for Federated Learning in Network Intrusion Detection**

本專案是一套聯邦學習（FL）網路入侵偵測系統，使用 **粒子群最佳化（PSO）** 選出每一輪參與訓練的客戶端，取代傳統的隨機抽樣。實驗資料集為 **CIC-IDS2017**（15 類別：BENIGN + 14 種攻擊），重點在 Non-IID 資料分佈下比較 PSO 與隨機選擇的準確率、收斂速度和運算開銷。

> This repository contains the code, results and manuscript for a federated-learning intrusion detection system on CIC-IDS2017. Each round's clients are chosen by Particle Swarm Optimization instead of uniform random sampling. Under Non-IID data with moderate-to-high participation, PSO raises final accuracy by up to ~9 percentage points and speeds up convergence by up to 9×, with typically < 5% compute overhead.

---

## 目錄

- [研究重點](#研究重點)
- [方法概述](#方法概述)
- [主要結果](#主要結果)
- [專案結構](#專案結構)
- [環境安裝](#環境安裝)
- [資料準備](#資料準備)
- [執行實驗](#執行實驗)
- [繪圖與結果分析](#繪圖與結果分析)
- [相關文件](#相關文件)
- [致謝與授權](#致謝與授權)

---

## 研究重點

傳統 FL 每輪隨機抽樣客戶端。在 Non-IID 情境下（每個節點只看得到少數幾種攻擊類型），隨機抽樣很容易漏掉某些類別，造成收斂慢、訓練不穩定，也浪費通訊資源。本研究的做法：

- 把「每輪選哪些客戶端」建模成連續最佳化問題，用 PSO 搜尋。
- 設計同時考量 **準確率改善、損失下降、類別多樣性、新鮮度** 的適應度函數。
- 在 IID / Non-IID 兩種設定、不同客戶端數 `K` 與參與率 `C` 下，跟隨機選擇做系統性比較。
- 聚合演算法支援 **FedAvg**、**FedProx** 與 **SCAFFOLD**（手動實作）。

## 方法概述

### 資料前處理

1. 讀取 CIC-IDS2017 的 8 個工作日 CSV，去掉欄位名稱前後空白。
2. 移除含 `inf` / `NaN` 的列。
3. 移除標準差為 0 的常數特徵（78 → **70** 個特徵）。
4. Z-score 標準化（`StandardScaler`）。
5. 將 15 種標籤對應為類別編號，並對多數類 `BENIGN` 做欠採樣。
6. 以 80/20 切分訓練集與測試集。

### 客戶端切分

- 總共 `NUM_TOTAL_CLIENTS = 200` 個模擬客戶端。
- **IID**：`NUM_CLASSES_PER_USER = 15`，每個客戶端持有全部類別。
- **Non-IID**：`NUM_CLASSES_PER_USER = 3`，每個客戶端只隨機分到 3 種類別。

### PSO 客戶端選擇

每一輪 FL 都會跑一次獨立的 PSO 搜尋：

| 元件 | 設計 |
|---|---|
| 粒子編碼 | `K` 維連續向量，每一維是一個候選客戶端的選擇權重 ∈ [0, 1] |
| 解碼 | 取權重最高的 top-n 個客戶端作為本輪參與者 |
| 冷啟動 | 前 5 輪用隨機選擇，先累積歷史資訊 |
| 慣性權重 | 隨 FL 輪次從 `0.9` 線性遞減到 `0.4`（先探索、後利用） |
| 適應度 | `0.4·準確率改善 + 0.3·損失下降 + 0.2·類別多樣性 + 0.1·新鮮度` |

核心類別（皆位於 `federated_CICIDS_PSO.py`）：

- `ClientHistoryTracker`：記錄每個客戶端的類別分佈，以及每輪的準確率 / 損失變化，作為適應度的輸入。
- `PSOClientSelector`：執行 PSO 搜尋，輸出本輪選中的客戶端子集。
- `ScaffoldTrainer`：SCAFFOLD（Karimireddy et al., 2020）的手動實作，在 `AVERAGING_MODEL = 2` 時使用。

詳細虛擬碼見 [`PSO_PSEUDOCODE.md`](PSO_PSEUDOCODE.md)，設計細節見 [`pso_client_selection_detail.md`](pso_client_selection_detail.md)。

### PSO 參數

| 參數 | 值 | 說明 |
|---|---|---|
| `PSO_NUM_PARTICLES` | 20 | 粒子數 |
| `PSO_MAX_ITER` | 10 | 每輪 PSO 迭代次數 |
| `PSO_W_MAX` / `PSO_W_MIN` | 0.9 / 0.4 | 慣性權重（線性遞減） |
| `PSO_C1` / `PSO_C2` | 1.5 / 2.0 | 個體 / 社會學習因子 |
| `PSO_V_MAX` | 0.5 | 最大速度 |
| `FITNESS_WEIGHT_*` | 0.4 / 0.3 / 0.2 / 0.1 | 準確率 / 損失 / 多樣性 / 新鮮度 |

### 模型與訓練

- 本地模型：前饋式神經網路（FNN，`SELECTED_MODEL = 'First FNN'` 或 `'Second FNN'`）。
- 框架：TensorFlow Federated 0.84（FedAvg / FedProx），SCAFFOLD 為自行實作。
- 每組設定訓練 `NUM_ROUNDS_FL = 200` 輪；本地 epoch = 5，batch size = 64。
- 學習率：client `0.005`、server `1.0`；FedProx 的 `μ = 0.1`。

## 主要結果

以下為 Non-IID（每客戶端 3 類）、FedAvg、FNN、200 輪的評估準確率（完整數據見 [`ABSTRACT.md`](ABSTRACT.md)）：

| K | C | Random 最終 | PSO 最終 | 差異 |
|:-:|:-:|:-:|:-:|:-:|
| 50 | 0.1 | 94.05% | 80.09% | −13.96% |
| 50 | 0.25 | 89.42% | 89.92% | +0.50% |
| 50 | 0.5 | 85.12% | 94.10% | **+8.98%** |
| 50 | 0.75 | 87.48% | 94.22% | **+6.74%** |
| 50 | 1.0 | 87.49% | 94.33% | **+6.84%** |
| 100 | 0.25 | 90.13% | 90.39% | +0.25% |
| 100 | 0.75 | 90.38% | 92.89% | **+2.51%** |

重點結論：

- **Non-IID、C ≥ 0.25**：PSO 優勢明顯。最終準確率最多提升約 9 個百分點；收斂最多快 9 倍（K=50、C=0.75：162 輪 → 18 輪）；10 組實驗中有 9 組評估損失更低。
- **IID**：PSO 帶來小幅但穩定的提升（+0.03% ~ +0.22%），沒有任何一組退化。
- **大規模網路（K=100）**：隨機選擇本身因大數法則較穩定，PSO 的貢獻主要變成 **加速收斂**（C=0.5 時達到 90% 準確率所需輪數 131 → 58）。
- **極低參與率（C=0.1）**：PSO 傾向過度利用，可能造成類別覆蓋不足而退化。這是目前已知的限制。
- **運算開銷**：大多數設定下低於 5%。

<p align="center">
  <img src="Code%20%26%20Results/Matlab%20code/simulation_scripts/CICIDS_PSO/comparison_figures/comparison_curves_K50.png" width="80%" alt="PSO vs Random, K=50">
</p>
<p align="center">
  <img src="Code%20%26%20Results/Matlab%20code/simulation_scripts/CICIDS_PSO/comparison_figures/rounds_to_90pct.png" width="60%" alt="Rounds to reach 90% accuracy">
</p>

## 專案結構

```
.
├── Code & Results/
│   ├── TensorFlow code/              # 主要程式碼（TFF 實驗）
│   │   ├── federated_CICIDS_PSO.py   # ★ PSO 客戶端選擇 + FL 訓練（主程式）
│   │   ├── federated_CICIDS.py       # 隨機選擇 baseline（相同資料流程）
│   │   ├── compare_fedavg_fedprox.py # PSO+FedAvg vs PSO+FedProx 比較
│   │   ├── monitor.py                # 訓練 / GPU 監控
│   │   ├── diagnose_data.py          # 資料診斷
│   │   ├── requirements.txt          # 套件版本
│   │   └── federated_EMNIST.py, federated_CIFAR.py, centalized_*.py ...  # 早期對照實驗
│   ├── Matlab code/simulation_scripts/
│   │   ├── CICIDS_PSO/               # ★ PSO vs Random 繪圖與比較腳本、輸出圖表
│   │   ├── 3_cicids/                 # CIC-IDS 隨機選擇結果繪圖
│   │   ├── 2_flchain/                # EMNIST / CIFAR FL 結果
│   │   └── 1_blockchain_analysis/    # （舊）區塊鏈延遲分析
│   ├── Figures/                      # 論文用圖與產圖腳本
│   ├── Queue code/                   # （舊）區塊鏈排隊模擬腳本，不可直接執行
│   ├── Data/                         # CIC-IDS2017 原始 CSV（不納入版控）
│   └── OUTPUTS/                      # 訓練輸出（不納入版控）
├── LaTeX files/                      # 論文原始檔（main.tex、bib.bib、圖檔）
├── 流程圖/                            # Mermaid 系統架構與流程圖
├── docs/superpowers/                 # SCAFFOLD 設計規格與實作計畫
├── ABSTRACT.md                       # 論文摘要與實驗數據紀錄
├── RESEARCH_DIRECTION.md             # 研究方向決策紀錄
├── PSO_PSEUDOCODE.md / .tex / .docx  # PSO 演算法虛擬碼
├── chapter4_empirical_analysis.md    # 第四章實證分析
└── 實驗報告_PSO聯邦學習入侵偵測系統.md / .html
```

> **研究方向說明**：本專案最初延伸自區塊鏈聯邦學習（FLchain）研究，2026-02-24 起改為專注於 PSO 客戶端選擇（見 [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md)）。`Queue code/` 與 `1_blockchain_analysis/` 是歷史遺留內容，跟目前的研究主軸無關。

## 環境安裝

需求：Linux / WSL2、Python 3.10、（建議）NVIDIA GPU。

```bash
# 建立 conda 環境
conda create -n fl_chain python=3.10
conda activate fl_chain

# 安裝套件（TensorFlow 2.14.1、TensorFlow Federated 0.84.0 等）
pip install -r "Code & Results/TensorFlow code/requirements.txt"
```

## 資料準備

CIC-IDS2017 資料集因檔案太大，沒有放進 repo。請到 [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) 下載 **MachineLearningCVE** 版本，把 8 個 CSV 放到：

```
Code & Results/Data/CIC-IDS2017/MachineLearningCVE/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

## 執行實驗

```bash
conda activate fl_chain
cd "Code & Results/TensorFlow code"

# PSO 客戶端選擇
python federated_CICIDS_PSO.py

# 隨機選擇 baseline
python federated_CICIDS.py
```

主要設定都在 `federated_CICIDS_PSO.py` 開頭的 `PARAMETERS` 區塊：

| 參數 | 說明 |
|---|---|
| `AVERAGING_MODEL` | `0` = FedAvg、`1` = FedProx、`2` = SCAFFOLD（**目前預設為 2；要重現論文主要結果請設為 0**） |
| `NUM_CLASSES_PER_USER` | `15` = IID、`3` = Non-IID |
| `NUM_CLIENTS_PER_ROUND` | 候選客戶端數 `K`，論文使用 `[50, 100]` |
| `PERCENTAGES` | 參與率 `C`，論文使用 `[0.1, 0.25, 0.5, 0.75, 1]` |
| `NUM_ROUNDS_FL` | 通訊輪數，預設 200 |
| `SELECTED_MODEL` | `'First FNN'` / `'Second FNN'` |

每組 `(K, C)` 都要跑 200 輪，整組參數掃描需要數小時，建議放到背景執行：

```bash
nohup python federated_CICIDS_PSO.py > training_output.log 2>&1 &
tail -f training_output.log
```

### 輸出

結果寫入 `Code & Results/OUTPUTS/output_tensorflow/`：

```
results_cicids/            # 隨機選擇
results_cicids_pso/        # PSO
└── num_classes_{15|3}_fnn/
    ├── {prefix}train_loss_K{K}_{C}.txt
    ├── {prefix}test_accuracy_K{K}_{C}.txt / {prefix}test_loss_K{K}_{C}.txt
    ├── {prefix}eval_accuracy_K{K}_{C}.txt / {prefix}eval_loss_K{K}_{C}.txt
    ├── {prefix}iteration_time_K{K}_{C}.txt
    ├── {prefix}pso_convergence_K{K}_{C}.txt / {prefix}pso_round_fitness_K{K}_{C}.txt
    └── PSO 收斂圖（每輪適應度曲線、跨輪適應度趨勢）
trained_models/            # 最終 Keras 模型
```

`{prefix}` 依聚合方式而定：FedAvg 為 `PSO_`、FedProx 為 `PSO_FedProx_mu{μ}_`、SCAFFOLD 為 `PSO_SCAFFOLD_`；使用 Second FNN 時前面再加上 `SecondFNN_`。

## 繪圖與結果分析

跑完 PSO 與 Random 兩組實驗後：

```bash
cd "Code & Results/Matlab code/simulation_scripts/CICIDS_PSO"

python compare_pso_vs_random.py        # PSO vs Random 比較圖、表格 → comparison_figures/
python Plot_CICIDS_PSO_Python.py       # PSO 訓練曲線 → pso_figures/、pso_figures_noniid/
python Plot_CICIDS_FedProx_Python.py   # PSO + FedProx 結果

cd "../../../TensorFlow code"
python compare_fedavg_fedprox.py       # FedAvg vs FedProx 數值比較
```

## 相關文件

| 文件 | 內容 |
|---|---|
| [`ABSTRACT.md`](ABSTRACT.md) | 中文摘要與完整實驗數據 |
| [`chapter4_empirical_analysis.md`](chapter4_empirical_analysis.md) | 實證分析章節 |
| [`why_higher_C_lower_accuracy.md`](why_higher_C_lower_accuracy.md) | 為何參與率較高時隨機選擇準確率反而下降 |
| [`eval_accuracy_eval_loss_K50_K100_summary.md`](eval_accuracy_eval_loss_K50_K100_summary.md) | K=50 / K=100 評估指標整理 |
| [`實驗報告_PSO聯邦學習入侵偵測系統.md`](實驗報告_PSO聯邦學習入侵偵測系統.md) | 完整實驗報告 |
| [`流程圖/`](流程圖/) | 系統架構、訓練流程、PSO 演算法等 Mermaid 圖 |
| [`docs/superpowers/`](docs/superpowers/) | SCAFFOLD 聚合模式的設計規格與實作計畫 |

## 致謝與授權

本專案的程式碼基礎延伸自 Francesc Wilhelmi、Lorenza Giupponi、Paolo Dini 的
[*Blockchain-enabled Server-less Federated Learning*](https://github.com/fwilhelmi/blockchain_enabled_federated_learning)（[arXiv:2112.07938](https://arxiv.org/abs/2112.07938)），原始引用資訊見 [`CITATION.cff`](CITATION.cff)。

資料集：I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *ICISSP*, 2018.

本專案以 [GNU General Public License v3.0](LICENSE) 授權釋出。
