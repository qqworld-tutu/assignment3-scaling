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


def fit_frontier_loss(
    budgets: np.ndarray, losses: np.ndarray
) -> tuple[float, float, float]:
    """
    Fit L(C) = A + B * C^b on the frontier.
    We grid-search A below min(loss) and fit B, b in log-log space.
    """
    min_loss = float(losses.min())
    best = None

    for A in np.linspace(min_loss - 1.5, min_loss - 1e-4, 20000):
        y = losses - A
        if np.any(y <= 0):
            continue
        b, log_B = np.polyfit(np.log10(budgets), np.log10(y), deg=1)
        B = 10**log_B
        pred = A + B * (budgets**b)
        mse = float(np.mean((pred - losses) ** 2))
        if best is None or mse < best[0]:
            best = (mse, A, B, b)

    if best is None:
        raise RuntimeError("Could not fit frontier loss curve.")

    _, A, B, b = best
    return A, B, b


def save_plot(
    x_points: np.ndarray,
    y_points: np.ndarray,
    a: float,
    b: float,
    y_label: str,
    title: str,
    output_path: Path,
) -> None:
    x_fit = np.logspace(np.log10(x_points.min()), np.log10(1e19), 400)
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


def save_loss_plot(
    budgets: np.ndarray,
    losses: np.ndarray,
    A: float,
    B: float,
    b: float,
    output_path: Path,
) -> None:
    x_fit = np.logspace(np.log10(budgets.min()), np.log10(1e19), 400)
    y_fit = A + B * (x_fit**b)

    plt.figure(figsize=(8, 5))
    plt.scatter(budgets, losses, label="Frontier loss", s=36)
    plt.plot(x_fit, y_fit, label=f"Fit: L(C) = {A:.3f} + {B:.3e} * C^{b:.4f}")
    plt.xscale("log")
    plt.xlabel("Compute budget C (FLOPs)")
    plt.ylabel("Optimal training loss")
    plt.title("IsoFLOPs Scaling Law: Frontier Loss")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    data_path = Path("data/isoflops_curves_fit_subset.json")
    output_dir = Path("outputs/main_exp_subset")
    output_dir.mkdir(parents=True, exist_ok=True)

    with data_path.open("r", encoding="utf-8") as f:
        runs = json.load(f)

    best_by_budget: dict[float, dict] = {}
    for run in runs:
        c = float(run["compute_budget"])
        if c not in best_by_budget or run["final_loss"] < best_by_budget[c]["final_loss"]:
            best_by_budget[c] = run

    budgets = np.array(sorted(best_by_budget.keys()), dtype=float)
    n_opt = np.array([float(best_by_budget[c]["parameters"]) for c in budgets], dtype=float)
    loss_opt = np.array([float(best_by_budget[c]["final_loss"]) for c in budgets], dtype=float)
    d_opt = budgets / (6.0 * n_opt)

    a_n, b_n = fit_power_law(budgets, n_opt)
    a_d, b_d = fit_power_law(budgets, d_opt)
    A, B, b_loss = fit_frontier_loss(budgets, loss_opt)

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
    save_loss_plot(
        budgets=budgets,
        losses=loss_opt,
        A=A,
        B=B,
        b=b_loss,
        output_path=output_dir / "chinchilla_isoflops_frontier_loss.png",
    )

    c_target = 1e19
    n_target = a_n * (c_target**b_n)
    d_target = a_d * (c_target**b_d)
    loss_target = A + B * (c_target**b_loss)

    print("Best point at each compute budget:")
    for c in budgets:
        print(best_by_budget[float(c)])

    print()
    print(f"N*(1e19 FLOPs) = {n_target:.6e} parameters")
    print(f"D*(1e19 FLOPs) = {d_target:.6e} tokens")
    print(f"Predicted optimal loss at 1e19 FLOPs = {loss_target:.6f}")

    print(f"Saved plot: {output_dir / 'chinchilla_isoflops_model_size.png'}")
    print(f"Saved plot: {output_dir / 'chinchilla_isoflops_dataset_size.png'}")
    print(f"Saved plot: {output_dir / 'chinchilla_isoflops_frontier_loss.png'}")


if __name__ == "__main__":
    main()
