# CS336 Assignment 3 Scaling Laws

This repository contains the write-up and code artifacts for both assignment parts:

- `chinchilla_isoflops`: reproduce the IsoFLOPs scaling-law review on the provided synthetic dataset
- `scaling_laws`: construct a scaling law from API runs and predict the best model at `1e19` FLOPs

## Contents

- `reports/Assignment3 Writeup.md`: main report in Chinese
- `reports/scaling_laws_submission.md`: final submission summary for the Google Form
- `data/`: main experiment data and API run history
- `scripts/chinchilla_isoflops.py`: Part 1 IsoFLOPs review script
- `scripts/chinchilla_main_exp.py`: Part 2 fitting and prediction script
- `scripts/lr.py`, `scripts/oom.py`, `scripts/previous.py`, `scripts/main_exp.py`: helper scripts used during experiment design and data collection
- `outputs/chinchilla_isoflops_*.png`: Part 1 plots
- `outputs/main_exp/`: Part 2 plots
- `outputs/feasibility_probe.csv`, `outputs/lr.txt`: supporting outputs from feasibility and LR exploration

## Main Prediction

- Optimal non-embedding parameter count: `19,464,192`
- Suggested hyperparameters:
  - `d_model=384`
  - `num_layers=11`
  - `num_heads=6`
  - `batch_size=128`
  - `learning_rate=4e-4`
  - `train_flops=1e19`
- Predicted final loss: `3.0291`
