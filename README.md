# Federated learning for greenhouse tomato yield prediction

Simulated federated learning over six greenhouse compartments from the
2nd Autonomous Greenhouse Challenge (WUR). Each compartment is one non-IID client.
The goal is to predict the yield of each harvest (ProdA + ProdB, kg/m2).

The project compares three setups:

- **Sync FedAvg** (baseline)
- **Async FedBuff** (buffer K=3, staleness weight (1+s)^-0.5)
- **Proposed**: async FedBuff + FedProx (mu=0.01) + top-k sparsification + 8-bit quantization + error feedback

These are run on a custom discrete-event server, built with Flower `NumPyClient`s. The server emulates
network delay, bandwidth and dropout with a fixed seed, and logs RMSE, MAE, R2, bytes and simulated
time for every model version. Centralized training is the reference.

## Layout

```
configs/   model.yaml (model and training settings), fl.yaml (network, async, compression, targets)
src/data/  loading and cleaning raw CSVs, harvest-level features, splits, federated scaling stats
src/fl/    client, network emulator, compression, sync/async server, time-to-target, experiment presets
src/       model (small MLP / linear), local training (FedProx), metrics, centralized baselines
scripts/   build dataset, run centralized and FL experiments, summarize, tables, figures
tests/     pytest suite
```

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```

The dataset is not included. Download the 2nd Autonomous Greenhouse Challenge data from WUR and put it in a
folder named `2nd AGC dataset/` in the repository root. The code only reads that folder.

## Running

```bash
.venv/Scripts/python scripts/build_dataset.py      # -> data_processed/samples.parquet
.venv/Scripts/python scripts/run_central.py        # centralized baselines (--reselect redoes the grid search)
.venv/Scripts/python scripts/run_fl.py --method sync_fedavg --model mlp --seed 0   # reference sync runs: repeat for --model mlp/linear, --seed 0-4
.venv/Scripts/python scripts/compute_targets.py    # locks time-to-target thresholds
.venv/Scripts/python scripts/run_experiments.py    # full grid (190 runs, resumable)
.venv/Scripts/python scripts/summarize.py          # results/summary/T1-T7
.venv/Scripts/python scripts/report_tables.py      # results/summary/report_tables.md
.venv/Scripts/python scripts/make_figures.py       # results/figures/
.venv/Scripts/python -m pytest -v
```

Single run example:

```bash
.venv/Scripts/python scripts/run_fl.py --method proposed --model mlp --seed 0 --dropout 0.3
```

On Linux or macOS, use `.venv/bin/python`. Some tests read the raw dataset, so they need it in place.
