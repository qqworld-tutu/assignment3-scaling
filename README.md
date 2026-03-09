# CS336 Assignment 3 Scaling Laws

This repository contains the write-up and supporting artifacts for the CS336 Assignment 3 scaling laws problem.

## Contents

- `reports/Assignment3 Writeup.md`: main report in Chinese
- `reports/scaling_laws_submission.md`: final submission summary
- `data/isoflops_curves_main_exp.json`: main 16-point IsoFLOPs dataset used for fitting
- `data/previous_runs.jsonl`: pilot and experiment history exported from the training API
- `scripts/chinchilla_main_exp.py`: fitting and plotting script
- `outputs/main_exp/`: generated figures for model size, dataset size, and frontier loss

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
