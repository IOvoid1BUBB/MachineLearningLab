"""Finite regression metrics and plots for a completed experiment."""

from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted) -> dict[str, float]:
    if len(actual) < 2:
        raise ValueError("At least two observations are required for R².")
    mse = float(mean_squared_error(actual, predicted))
    results = {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)),
    }
    if not all(np.isfinite(value) for value in results.values()):
        raise ValueError("Evaluation produced nonfinite metrics.")
    return results


def select_best_model(models: list[dict]) -> str:
    """Resolve ties by the fixed candidate order; test scores are never consulted."""
    return min(models, key=lambda model: model["validation"]["mae"])["name"]


def plot_results(metrics: dict, actual, predicted, output_dir: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_dir.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    positions = np.arange(len(metrics["models"]))
    for offset, split in [(-0.2, "validation"), (0.2, "test")]:
        axes.bar(
            positions + offset,
            [entry[split]["mae"] for entry in metrics["models"]],
            width=0.4,
            label="CV mean" if split == "validation" else "Holdout",
        )
    axes.set_xticks(positions, [entry["name"] for entry in metrics["models"]], rotation=15)
    axes.set(title="Historical listing price errors", ylabel="MAE (PLN)", xlabel="Model")
    axes.legend()
    figure.savefig(output_dir / "model_comparison.png", dpi=150)

    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.scatter(predicted, np.asarray(actual) - np.asarray(predicted), alpha=0.4, s=12)
    axes.axhline(0, color="black", linewidth=1)
    axes.set(
        title=f"Holdout residuals: {metrics['best_model']}",
        xlabel="Predicted historical listing price (PLN)",
        ylabel="Actual − predicted (PLN)",
    )
    figure.savefig(output_dir / "residuals.png", dpi=150)
