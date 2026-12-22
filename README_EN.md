**English** | [繁體中文](README.md)

# PSO-Optimized Client Selection for Federated Learning in Network Intrusion Detection

**基於粒子群最佳化客戶端選擇之聯邦學習網路入侵偵測系統**

This project is a federated learning (FL) network intrusion detection system. Instead of sampling clients at random each round, it chooses them with **Particle Swarm Optimization (PSO)**. Experiments use the **CIC-IDS2017** dataset (15 classes: BENIGN + 14 attack types). They compare PSO with random selection on accuracy, convergence speed and compute overhead, with a focus on Non-IID data.

> Most supporting documents in this repository (abstract, experiment report, analysis notes, flow diagrams) are written in Traditional Chinese.

---

## Contents

- [Research Focus](#research-focus)
- [Method](#method)
- [Key Results](#key-results)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Running Experiments](#running-experiments)
- [Plotting and Analysis](#plotting-and-analysis)
- [Related Documents](#related-documents)
- [Acknowledgements and License](#acknowledgements-and-license)

---

## Research Focus

Standard FL samples clients uniformly at random each round. With Non-IID data, where each node sees only a few attack types, random sampling often misses some classes entirely. That slows convergence, makes training unstable and wastes communication. This work:

- Treats "which clients participate this round" as a continuous optimization problem and solves it with PSO.
- Uses a fitness function that combines **accuracy improvement, loss reduction, class diversity and freshness**.
- Compares PSO against random selection under IID and Non-IID settings, across client counts `K` and participation rates `C`.
- Supports **FedAvg**, **FedProx** and **SCAFFOLD** (hand-written implementation) for aggregation.

## Method

### Data Preprocessing

1. Load the 8 weekday CIC-IDS2017 CSVs and strip whitespace from column names.
2. Drop rows containing `inf` / `NaN`.
3. Remove zero-variance features (78 → **70** features).
4. Z-score standardization (`StandardScaler`).
5. Map the 15 labels to class indices and undersample the majority `BENIGN` class.
6. Split 80/20 into training and test sets.

### Client Partitioning

- `NUM_TOTAL_CLIENTS = 200` simulated clients.
- **IID**: `NUM_CLASSES_PER_USER = 15`, so every client holds all classes.
- **Non-IID**: `NUM_CLASSES_PER_USER = 3`, so each client gets 3 randomly chosen classes.

### PSO Client Selection

Every FL round runs its own PSO search:

| Component | Design |
|---|---|
| Particle encoding | A `K`-dim continuous vector; each dimension is one candidate client's selection weight ∈ [0, 1] |
| Decoding | The top-n highest-weighted clients participate this round |
| Warm-up | The first 5 rounds use random selection to build up history |
| Inertia weight | Decays linearly from `0.9` to `0.4` across FL rounds (explore first, then exploit) |
| Fitness | `0.4·accuracy gain + 0.3·loss reduction + 0.2·class diversity + 0.1·freshness` |

Core classes (all in `federated_CICIDS_PSO.py`):

- `ClientHistoryTracker`: records each client's class distribution and per-round accuracy / loss changes. These are the inputs to the fitness function.
- `PSOClientSelector`: runs the PSO search and returns the client subset for the round.
- `ScaffoldTrainer`: a hand-written SCAFFOLD (Karimireddy et al., 2020), used when `AVERAGING_MODEL = 2`.

See [`PSO_PSEUDOCODE.md`](PSO_PSEUDOCODE.md) for pseudocode and [`pso_client_selection_detail.md`](pso_client_selection_detail.md) for design details (Chinese).

### PSO Parameters

| Parameter | Value | Description |
|---|---|---|
| `PSO_NUM_PARTICLES` | 20 | Number of particles |
| `PSO_MAX_ITER` | 10 | PSO iterations per FL round |
| `PSO_W_MAX` / `PSO_W_MIN` | 0.9 / 0.4 | Inertia weight (linear decay) |
| `PSO_C1` / `PSO_C2` | 1.5 / 2.0 | Cognitive / social coefficients |
| `PSO_V_MAX` | 0.5 | Velocity clamp |
| `FITNESS_WEIGHT_*` | 0.4 / 0.3 / 0.2 / 0.1 | Accuracy / loss / diversity / freshness |

### Model and Training

- Local model: feed-forward neural network (FNN; `SELECTED_MODEL = 'First FNN'` or `'Second FNN'`).
- Framework: TensorFlow Federated 0.84 (FedAvg / FedProx); SCAFFOLD is implemented by hand.
- Each configuration trains for `NUM_ROUNDS_FL = 200` rounds with 5 local epochs and batch size 64.
- Learning rates: client `0.005`, server `1.0`. FedProx uses `μ = 0.1`.

## Key Results

Eval accuracy under Non-IID (3 classes per client), FedAvg, FNN, 200 rounds. Full data is in [`ABSTRACT.md`](ABSTRACT.md).

| K | C | Random final | PSO final | Δ |
|:-:|:-:|:-:|:-:|:-:|
| 50 | 0.1 | 94.05% | 80.09% | −13.96% |
| 50 | 0.25 | 89.42% | 89.92% | +0.50% |
| 50 | 0.5 | 85.12% | 94.10% | **+8.98%** |
| 50 | 0.75 | 87.48% | 94.22% | **+6.74%** |
| 50 | 1.0 | 87.49% | 94.33% | **+6.84%** |
| 100 | 0.25 | 90.13% | 90.39% | +0.25% |
| 100 | 0.75 | 90.38% | 92.89% | **+2.51%** |

Findings:

- **Non-IID, C ≥ 0.25**: PSO clearly wins. Final accuracy improves by up to ~9 percentage points. Convergence is up to 9× faster (K=50, C=0.75: 162 → 18 rounds). Eval loss is lower in 9 of 10 runs.
- **IID**: PSO gives small but consistent gains (+0.03% to +0.22%) and never does worse.
- **Larger networks (K=100)**: random selection is already more stable thanks to the law of large numbers, so PSO mainly **speeds up convergence**. At C=0.5, rounds needed to reach 90% accuracy drop from 131 to 58.
- **Very low participation (C=0.1)**: PSO tends to over-exploit and can miss classes, which hurts accuracy. This is a known limitation.
- **Overhead**: under 5% in most configurations.

<p align="center">
  <img src="Code%20%26%20Results/Matlab%20code/simulation_scripts/CICIDS_PSO/comparison_figures/comparison_curves_K50.png" width="80%" alt="PSO vs Random, K=50">
</p>
<p align="center">
  <img src="Code%20%26%20Results/Matlab%20code/simulation_scripts/CICIDS_PSO/comparison_figures/rounds_to_90pct.png" width="60%" alt="Rounds to reach 90% accuracy">
</p>

## Repository Layout

```
.
├── Code & Results/
│   ├── TensorFlow code/              # Main code (TFF experiments)
│   │   ├── federated_CICIDS_PSO.py   # ★ PSO client selection + FL training (main script)
│   │   ├── federated_CICIDS.py       # Random-selection baseline (same data pipeline)
│   │   ├── compare_fedavg_fedprox.py # PSO+FedAvg vs PSO+FedProx comparison
│   │   ├── monitor.py                # Training / GPU monitor
│   │   ├── diagnose_data.py          # Data diagnostics
│   │   ├── requirements.txt          # Pinned dependencies
│   │   └── federated_EMNIST.py, federated_CIFAR.py, centalized_*.py ...  # Earlier reference experiments
│   ├── Matlab code/simulation_scripts/
│   │   ├── CICIDS_PSO/               # ★ PSO vs Random plotting/comparison scripts and figures
│   │   ├── 3_cicids/                 # CIC-IDS random-selection plots
│   │   ├── 2_flchain/                # EMNIST / CIFAR FL results
│   │   └── 1_blockchain_analysis/    # (legacy) blockchain delay analysis
│   ├── Figures/                      # Paper figures and figure scripts
│   ├── Queue code/                   # (legacy) blockchain queue simulator scripts, not runnable
│   ├── Data/                         # Raw CIC-IDS2017 CSVs (not tracked)
│   └── OUTPUTS/                      # Training outputs (not tracked)
├── LaTeX files/                      # Manuscript source (main.tex, bib.bib, figures)
├── 流程圖/                            # Mermaid architecture and flow diagrams
├── docs/superpowers/                 # SCAFFOLD design spec and implementation plan
├── ABSTRACT.md                       # Abstract and experiment data log
├── RESEARCH_DIRECTION.md             # Research direction decision log
├── PSO_PSEUDOCODE.md / .tex / .docx  # PSO pseudocode
├── chapter4_empirical_analysis.md    # Chapter 4 empirical analysis
└── 實驗報告_PSO聯邦學習入侵偵測系統.md / .html   # Experiment report
```

> **About the research direction**: this project started as an extension of blockchain-enabled federated learning (FLchain) research. Since 2026-02-24 it has focused only on PSO client selection (see [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md)). `Queue code/` and `1_blockchain_analysis/` are left over from that earlier work and are not part of the current research.

## Installation

Requirements: Linux / WSL2, Python 3.10, and (recommended) an NVIDIA GPU.

```bash
# Create the conda environment
conda create -n fl_chain python=3.10
conda activate fl_chain

# Install dependencies (TensorFlow 2.14.1, TensorFlow Federated 0.84.0, ...)
pip install -r "Code & Results/TensorFlow code/requirements.txt"
```

## Data Preparation

CIC-IDS2017 is too large to include in the repo. Download the **MachineLearningCVE** version from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) and place the 8 CSVs in:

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

## Running Experiments

```bash
conda activate fl_chain
cd "Code & Results/TensorFlow code"

# PSO client selection
python federated_CICIDS_PSO.py

# Random-selection baseline
python federated_CICIDS.py
```

The main settings live in the `PARAMETERS` block at the top of `federated_CICIDS_PSO.py`:

| Parameter | Description |
|---|---|
| `AVERAGING_MODEL` | `0` = FedAvg, `1` = FedProx, `2` = SCAFFOLD (**currently defaults to 2; set it to 0 to reproduce the paper's main results**) |
| `NUM_CLASSES_PER_USER` | `15` = IID, `3` = Non-IID |
| `NUM_CLIENTS_PER_ROUND` | Candidate client count `K`; the paper uses `[50, 100]` |
| `PERCENTAGES` | Participation rate `C`; the paper uses `[0.1, 0.25, 0.5, 0.75, 1]` |
| `NUM_ROUNDS_FL` | Communication rounds, default 200 |
| `SELECTED_MODEL` | `'First FNN'` / `'Second FNN'` |

Each `(K, C)` combination runs 200 rounds, so a full sweep takes hours. Running in the background is recommended:

```bash
nohup python federated_CICIDS_PSO.py > training_output.log 2>&1 &
tail -f training_output.log
```

### Outputs

Results are written to `Code & Results/OUTPUTS/output_tensorflow/`:

```
results_cicids/            # Random selection
results_cicids_pso/        # PSO
└── num_classes_{15|3}_fnn/
    ├── {prefix}train_loss_K{K}_{C}.txt
    ├── {prefix}test_accuracy_K{K}_{C}.txt / {prefix}test_loss_K{K}_{C}.txt
    ├── {prefix}eval_accuracy_K{K}_{C}.txt / {prefix}eval_loss_K{K}_{C}.txt
    ├── {prefix}iteration_time_K{K}_{C}.txt
    ├── {prefix}pso_convergence_K{K}_{C}.txt / {prefix}pso_round_fitness_K{K}_{C}.txt
    └── PSO convergence plots (per-round fitness curves, cross-round fitness trend)
trained_models/            # Final Keras models
```

`{prefix}` depends on the aggregation method: `PSO_` for FedAvg, `PSO_FedProx_mu{μ}_` for FedProx, and `PSO_SCAFFOLD_` for SCAFFOLD. When Second FNN is selected, `SecondFNN_` is prepended.

## Plotting and Analysis

After running both the PSO and Random experiments:

```bash
cd "Code & Results/Matlab code/simulation_scripts/CICIDS_PSO"

python compare_pso_vs_random.py        # PSO vs Random figures and table → comparison_figures/
python Plot_CICIDS_PSO_Python.py       # PSO training curves → pso_figures/, pso_figures_noniid/
python Plot_CICIDS_FedProx_Python.py   # PSO + FedProx results

cd "../../../TensorFlow code"
python compare_fedavg_fedprox.py       # FedAvg vs FedProx numeric comparison
```

## Related Documents

All documents below are in Traditional Chinese.

| Document | Content |
|---|---|
| [`ABSTRACT.md`](ABSTRACT.md) | Abstract and full experimental data |
| [`chapter4_empirical_analysis.md`](chapter4_empirical_analysis.md) | Empirical analysis chapter |
| [`why_higher_C_lower_accuracy.md`](why_higher_C_lower_accuracy.md) | Why random selection loses accuracy at higher participation rates |
| [`eval_accuracy_eval_loss_K50_K100_summary.md`](eval_accuracy_eval_loss_K50_K100_summary.md) | Eval metric summary for K=50 / K=100 |
| [`實驗報告_PSO聯邦學習入侵偵測系統.md`](實驗報告_PSO聯邦學習入侵偵測系統.md) | Full experiment report |
| [`流程圖/`](流程圖/) | Mermaid diagrams: system architecture, training flow, PSO algorithm, etc. |
| [`docs/superpowers/`](docs/superpowers/) | SCAFFOLD aggregation mode design spec and implementation plan |

## Acknowledgements and License

The codebase builds on
[*Blockchain-enabled Server-less Federated Learning*](https://github.com/fwilhelmi/blockchain_enabled_federated_learning) by Francesc Wilhelmi, Lorenza Giupponi and Paolo Dini ([arXiv:2112.07938](https://arxiv.org/abs/2112.07938)). Original citation metadata is in [`CITATION.cff`](CITATION.cff).

Dataset: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *ICISSP*, 2018.

Released under the [GNU General Public License v3.0](LICENSE).
