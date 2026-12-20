# Deep Learning in Cybersecurity, Assignment 1

Intrusion detection on the CIC-IDS2017 network flow dataset. We build a leak-free data pipeline, compare a PyTorch MLP with Logistic Regression and a tree model, and test all models under a distribution shift.

## Data

* Source: Canadian Institute for Cybersecurity, CIC-IDS2017 (https://www.unb.ca/cic/datasets/ids-2017.html).
* Version used: `GeneratedLabelledFlows.zip` (folder `TrafficLabelling`, 8 CSV files, 85 columns).
* The data is not in this repository (it is too big for GitHub). Unzip it to `data/raw/TrafficLabelling/`.

## Project structure

```
data/raw/            original CSV files (not in git)
data/processed/      cleaned arrays and cache (not in git)
notebooks/           one notebook for each part of the assignment
src/                 shared helper functions (dlc_utils.py: metrics, threshold, timing; mlp.py: network and training loop)
results/tables/      small CSV tables used in the report
results/figures/     figures used in the report
report/              final report
```

## Notebooks

| Notebook | Part | Content |
|---|---|---|
| `01_audit_and_split.ipynb` | A | Data audit, leakage check, leak-free split, preprocessing |
| `02_baselines.ipynb` | B | Logistic Regression and tree model, tuning, timing |
| `03_mlp.ipynb` | C | PyTorch MLP, imbalance loss, early stopping, threshold |
| `04_benchmark_shift_errors.ipynb` | D | Multi-seed table, shift test, confusion matrices, error analysis |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order. Notebook 02 needs the files that notebook 01 saves in `data/processed`. It needs about 3 GB of free memory. If the computer has less memory, set `MAX_ROWS_PER_FILE` (for example to `100000`) in the first code cell and write this subset in the report.

## Key settings

* Seeds: 42 (data and split), and 42, 1024, 2026 for the model runs in Part D.
* Split: 10-minute time blocks, 20 folds, about 70% Train, 15% Validation, 15% Test.
* Shift slice: the Friday PortScan capture, kept out of Train, Validation and Test.

## Hardware used

* Computer: MacBook Air (Apple chip), PyTorch with `mps`.
* Fill in: chip, RAM, Python version.

## Use of Generative AI

Edit this part so it matches what you really did.

I used Claude (Anthropic) to help plan the project and to write the first version of the code in notebook 01. I ran the code on my computer, checked the results, and I can explain every step.
