import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y = a * x^b in log-log space."""
    log_x = np.log10(x)
    log_y = np.log10(y)
    b, log_a = np.polyfit(log_x, log_y, deg=1)
    a = 10**log_a
    return a, b


def save_plot(
    x_points: np.ndarray,
    y_points: np.ndarray,
    a: float,
    b: float,
    y_label: str,
    title: str,
    output_path: Path,
) -> None:
    x_fit = np.logspace(np.log10(x_points.min()), 24, 400)
    y_fit = a * (x_fit**b)

    plt.figure(figsize=(8, 5))
    plt.scatter(x_points, y_points, label="IsoFLOPs minima", s=36)
    plt.plot(x_fit, y_fit, label=f"Fit: y = {a:.3e} * C^{b:.4f}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Compute budget C (FLOPs)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    data_path = Path("data/isoflops_curves.json")
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    with data_path.open("r", encoding="utf-8") as f:
        runs = json.load(f)

    # For each compute budget C_i, pick the run with minimum final_loss.
    best_by_budget: dict[float, dict] = {}
    for run in runs:
        c = float(run["compute_budget"])
        if c not in best_by_budget or run["final_loss"] < best_by_budget[c]["final_loss"]:
            best_by_budget[c] = run

    budgets = np.array(sorted(best_by_budget.keys()), dtype=float)
    n_opt = np.array([float(best_by_budget[c]["parameters"]) for c in budgets], dtype=float)
    d_opt = budgets / (6.0 * n_opt)

    # Fit scaling laws N_opt(C) and D_opt(C) in log-log space.
    a_n, b_n = fit_power_law(budgets, n_opt)
    a_d, b_d = fit_power_law(budgets, d_opt)

    save_plot(
        x_points=budgets,
        y_points=n_opt,
        a=a_n,
        b=b_n,
        y_label="Optimal model size N (parameters)",
        title="Chinchilla IsoFLOPs Scaling Law: Model Size",
        output_path=output_dir / "chinchilla_isoflops_model_size.png",
    )
    save_plot(
        x_points=budgets,
        y_points=d_opt,
        a=a_d,
        b=b_d,
        y_label="Optimal dataset size D (tokens)",
        title="Chinchilla IsoFLOPs Scaling Law: Dataset Size",
        output_path=output_dir / "chinchilla_isoflops_dataset_size.png",
    )

    c_23 = 1e23
    c_24 = 1e24
    n_23 = a_n * (c_23**b_n)
    n_24 = a_n * (c_24**b_n)
    d_23 = a_d * (c_23**b_d)
    d_24 = a_d * (c_24**b_d)

    print(
        "Predicted optimal model size: "
        f"N*(1e23 FLOPs) = {n_23:.6e}, N*(1e24 FLOPs) = {n_24:.6e} parameters."
    )
    print(
        "Predicted optimal dataset size: "
        f"D*(1e23 FLOPs) = {d_23:.6e}, D*(1e24 FLOPs) = {d_24:.6e} tokens."
    )
    print(f"Saved plot: {output_dir / 'chinchilla_isoflops_model_size.png'}")
    print(f"Saved plot: {output_dir / 'chinchilla_isoflops_dataset_size.png'}")


if __name__ == "__main__":
    main()
