# Repository Guidelines

## Project Structure & Module Organization
This repository is organized around reproducibility for the paper on blockchain-enabled server-less federated learning. Core materials live under `Code & Results/`.

- `Code & Results/TensorFlow code/`: Python/TensorFlow Federated experiments, monitoring utilities, and shell launchers.
- `Code & Results/Queue code/`: queue-simulator batch scripts for blockchain delay studies.
- `Code & Results/Matlab code/`: MATLAB post-processing and plotting scripts.
- `Code & Results/Figures/` and `Code & Results/Outputs/`: generated figures and experiment outputs.
- `Code & Results/Data/`: local datasets and large artifacts. Avoid committing new raw data unless required.
- `LaTeX files/`: manuscript sources.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate`: create a local Python environment.
- `pip install -r 'Code & Results/TensorFlow code/requirements.txt'`: install the TensorFlow/TFF stack.
- `python 'Code & Results/TensorFlow code/federated_EMNIST.py'`: run a direct FL experiment.
- `bash 'Code & Results/TensorFlow code/run_script_mnist.sh'`: run the packaged MNIST workflow. Verify script targets before use; some launchers reference legacy filenames.
- `bash 'Code & Results/Queue code/script_all.sh'`: execute the queue simulation sweep.

## Coding Style & Naming Conventions
Use 4-space indentation in Python and keep new code consistent with existing script-style modules. Prefer `snake_case` for files, functions, and variables, matching names such as `federated_CIFAR.py` and `plot_pso_flchain.py`. Keep configuration constants uppercase near the top of experiment scripts. Add short comments only where experiment logic is non-obvious.

## Testing Guidelines
There is no formal unit-test suite in this repository. Validate changes by running the smallest relevant experiment script and checking generated logs, metrics, or figures. For analysis changes, note the exact command, dataset, and output path used for verification.

## Commit & Pull Request Guidelines
Recent history mixes generic messages (`commit`) with descriptive ones; prefer short, imperative commit subjects such as `Update EMNIST preprocessing` or `Fix CIFAR output path`. PRs should include:

- scope of the experiment or script touched
- reproduction command(s)
- affected output directory or figure path
- screenshots or sample plots when visual results change

## Data & Configuration Tips
Large datasets and generated artifacts can make diffs noisy. Keep temporary logs out of commits, use relative paths where possible, and document any environment-specific assumptions such as Conda interpreter paths.
