"""Save evaluation visualisations to the results directory."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def save_comparison_plots(results, predictions, y_test, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, title, filename in [
        ("MAE", "MAE comparison", "mae_comparison.png"),
        ("RMSE", "RMSE comparison", "rmse_comparison.png"),
        ("R2 Score", "R² comparison", "r2_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(results["Algorithm"], results[metric])
        ax.set(title=title, xlabel="Regression algorithm", ylabel=metric)
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

    best_name = results.iloc[0]["Algorithm"]
    best_pred = predictions[best_name]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, best_pred, alpha=0.6)
    lo = min(float(np.min(y_test)), float(np.min(best_pred)))
    hi = max(float(np.max(y_test)), float(np.max(best_pred)))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set(title=f"Actual vs predicted — {best_name}",
           xlabel="Actual passenger count", ylabel="Predicted passenger count")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted_best_model.png", dpi=160)
    plt.close(fig)

def save_linear_diagnostics(y_test, predictions, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_test) - np.asarray(predictions)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(predictions, residuals, alpha=0.55)
    ax.axhline(0, linestyle="--")
    ax.set(title="Residuals vs predicted", xlabel="Predicted passenger count",
           ylabel="Residual (actual − predicted)")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals_vs_predicted.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=30, edgecolor="black")
    ax.set(title="Residual distribution", xlabel="Residual error", ylabel="Frequency")
    fig.tight_layout()
    fig.savefig(output_dir / "residual_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, predictions, alpha=0.55)
    lo = min(float(np.min(y_test)), float(np.min(predictions)))
    hi = max(float(np.max(y_test)), float(np.max(predictions)))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set(title="Actual vs predicted — Linear Regression",
           xlabel="Actual passenger count", ylabel="Predicted passenger count")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted_linear.png", dpi=160)
    plt.close(fig)
