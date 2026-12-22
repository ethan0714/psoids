# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

This repo is the code/results/paper reproducibility package for research on **PSO (Particle Swarm
Optimization)-based client selection for Federated Learning applied to network intrusion detection**
(CIC-IDS2017 dataset). See `ABSTRACT.md` for the paper abstract and running experimental-data log, and
`RESEARCH_DIRECTION.md` for the pivot history.

**Important context (2026-02-24 decision, see `RESEARCH_DIRECTION.md`):** the project originally targeted
blockchain-enabled federated learning (hence `Code & Results/Queue code/` and `Matlab code/` blockchain-delay
simulation scripts, and the "blockchain_enabled_federated_learning" naming still seen in
`.agent/workflows/run-training.md`). That direction was dropped — there was never a blockchain
implementation — in favor of PSO client selection, which is now the sole research contribution. Treat the
blockchain/queue-simulator material as legacy background, not the active focus, unless the user says
otherwise.

## Repository layout

- `Code & Results/TensorFlow code/` — the active codebase: TensorFlow Federated (TFF) experiments.
- `Code & Results/Queue code/` — legacy blockchain queue-simulator shell scripts. These invoke a `main/`
  binary (`build_local`, `queue_main`) that does **not exist in this repo** — treat as non-runnable legacy.
- `Code & Results/Matlab code/simulation_scripts/` — MATLAB/Python post-processing and plotting, organized
  by topic: `1_blockchain_analysis/` (legacy), `2_flchain/` (EMNIST/CIFAR FL results), `3_cicids/` and
  `CICIDS_PSO/` (the active PSO vs. random comparison plots).
- `Code & Results/Data/CIC-IDS2017/MachineLearningCVE/` — expected location of the raw CIC-IDS2017 CSVs
  (not committed; must be sourced separately).
- `Code & Results/OUTPUTS/output_tensorflow/` — where training scripts write results: `results_cicids/`
  (random baseline), `results_cicids_pso/` (PSO), `trained_models/`, subdivided by
  `num_classes_{N}_fnn/` (N=15 → IID, N=3 → Non-IID) and further by `K{clients}_{participation}.txt`.
- `LaTeX files/` — manuscript source (`main.tex`, `bib.bib`, figures).
- `實驗報告_PSO聯邦學習入侵偵測系統.md` / `.html` — standalone experiment report (Chinese).
- `流程圖/` — Mermaid (`.mmd`) architecture/flow diagrams for the system.

## Running experiments

Per `.agent/workflows/run-training.md`, this project uses a **conda environment named `fl_chain`**:

```bash
conda activate fl_chain
cd "Code & Results/TensorFlow code"
python federated_CICIDS_PSO.py
```

- Conda env location: `~/miniconda3/envs/fl_chain`.
- Dependencies are pinned in `Code & Results/TensorFlow code/requirements.txt` (TensorFlow 2.14.1,
  `tensorflow_federated` 0.84.0, `tensorflow_privacy`, `scikit-learn`, etc.) — install with
  `pip install -r "Code & Results/TensorFlow code/requirements.txt"` inside that env.
- Training scripts are long-running (they sweep multiple `K` × participation-rate combinations over 200 FL
  rounds each — see below); run them in the background and tail `training_output.log` / monitor GPU via
  `monitor.py`'s `TrainingMonitor` rather than waiting synchronously.
- Some `run_script_*.sh` launchers under `TensorFlow code/` reference stale filenames/interpreter paths
  (e.g. `sFLchain_vs_aFLchain_MNIST.py`, a hardcoded `../../anaconda3/envs/torch/...` python) that predate
  the current `fl_chain` env — verify a script's target file and interpreter before trusting it, per
  `AGENTS.md`.
- No unit-test suite exists. Validate changes by running the smallest relevant experiment script and
  inspecting the logs/metrics/figures it produces.

## Core architecture: `federated_CICIDS_PSO.py`

This is the main, active script (~880 lines) and the one most likely to be edited. Its sibling
`federated_CICIDS.py` is the random-selection baseline with the same data pipeline — PSO client selection is
a drop-in replacement for its `np.random.choice(...)` selection line, so the two scripts should be kept
structurally comparable when changed.

Pipeline, in order:

1. **Data loading/preprocessing** (`load_and_preprocess_data`): reads the 8 CIC-IDS2017 weekday CSVs,
   strips column names, drops inf/NaN rows, removes constant-std features (78 → 70 features), applies
   `StandardScaler`, maps 15 label classes via `LABEL_MAPPING`, and undersamples the majority `BENIGN`
   class.
2. **Client partitioning** (`split_data_to_clients`, `CLIENT_ALLOWED_CLASSES`): splits data across
   `NUM_TOTAL_CLIENTS = 200` synthetic clients. `NUM_CLASSES_PER_USER` controls IID (15 = every client sees
   all classes) vs. Non-IID (3 = each client restricted to 3 random classes) — this is the key experimental
   axis alongside client count `K` (`NUM_CLIENTS_PER_ROUND = [50, 100]`) and participation rate `C`
   (`PERCENTAGES = [0.1, 0.25, 0.5, 0.75, 1]`).
3. **TFF model/training setup** (`create_keras_model`, `model_fn`): a feed-forward NN (`SELECTED_MODEL`
   toggles "First FNN"/"Second FNN"), trained via `tff.learning.algorithms.build_weighted_fed_avg` or
   `build_weighted_fed_prox` (`AVERAGING_MODEL`), with separate client/server SGD learning rates.
4. **PSO client selection** — the research contribution, in two classes:
   - `ClientHistoryTracker`: records per-client class distributions and per-round accuracy/loss deltas,
     used as the input signal for fitness.
   - `PSOClientSelector`: each FL round runs its own PSO search (`PSO_NUM_PARTICLES` particles,
     `PSO_MAX_ITER` iterations) over a continuous K-dim vector (one weight per candidate client); top-n
     weights decode to the discrete selected client subset. Inertia weight linearly decays
     `PSO_W_MAX → PSO_W_MIN` across FL rounds; the first 5 rounds are a random-selection "warmup" to seed
     history before PSO takes over. Fitness combines accuracy improvement (0.4), loss reduction (0.3), class
     diversity (0.2), and freshness/under-participation (0.1) — see `FITNESS_WEIGHT_*` constants.
5. **Training loop**: for each `(K, percentage)` combination, runs `NUM_ROUNDS_FL = 200` communication
   rounds, calling `pso_selector.select_clients(round_num)` in place of random sampling, then feeding the
   selected clients through `iterative_process.next(...)`, evaluating on held-out test/eval client subsets,
   and updating the history tracker with the resulting accuracy/loss deltas.
6. **Output**: per-combination metrics (`train_loss`, `test_loss/accuracy`, `eval_loss/accuracy`,
   `iteration_time`) as `.txt` arrays, the final Keras model, and PSO convergence plots (per-round fitness
   curves and cross-round fitness trend), all written under
   `OUTPUTS/output_tensorflow/results_cicids_pso/num_classes_{N}_fnn/`.

Other scripts in `TensorFlow code/` (`federated_EMNIST.py`, `federated_CIFAR.py`,
`centalized_*.py`, `evaluate_models_test_dataset.py`, `diagnose_data.py`, `plot_pso_flchain.py`,
`sFLchain_vs_aFLchain.py`) are earlier/adjacent experiments (EMNIST/CIFAR FL baselines, centralized
baselines, plotting) from before the PSO pivot — useful as reference for the shared TFF patterns
(`make_federated_data`, `preprocess`, model_fn conventions) but not part of the active PSO research line.

## Coding conventions (from `AGENTS.md`)

- 4-space indentation; `snake_case` for files/functions/variables, matching existing scripts
  (`federated_CIFAR.py`, `plot_pso_flchain.py`).
- Configuration constants are uppercase near the top of each experiment script (see `federated_CICIDS_PSO.py`
  §0 `PARAMETERS` and §PSO `PARAMETERS`) — follow this when adding new tunables rather than scattering magic
  numbers inline.
- Comments (this repo mixes Chinese and English) are used only where PSO/experiment logic is non-obvious —
  follow that pattern rather than commenting routine TF/pandas calls.
- Commit subjects should be short and imperative (recent history has drifted to generic `commit` messages —
  don't follow that pattern for new commits).
