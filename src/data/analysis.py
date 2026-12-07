"""Exploratory analysis helpers for the cleaned cars dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.cleaner import CLEAN_COLUMNS
from src.data.loader import REPO_ROOT, sha256_file

DEFAULT_CLEAN_PATH = REPO_ROOT / "data" / "processed" / "cars_clean.csv"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "eda"


def load_clean_cars(path: Path | None = None) -> pd.DataFrame:
    """Load a previously exported cleaned CSV and validate its header."""
    clean_path = Path(path) if path is not None else DEFAULT_CLEAN_PATH
    if not clean_path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {clean_path}. Run: python -m src.data prepare"
        )
    frame = pd.read_csv(clean_path)
    expected = list(CLEAN_COLUMNS)
    if list(frame.columns) != expected:
        raise ValueError(
            f"Unexpected cleaned CSV columns: {list(frame.columns)}; expected {expected}"
        )
    return frame


def summarize_clean_cars(frame: pd.DataFrame) -> dict[str, object]:
    """Return compact EDA summary statistics for documentation and reports."""
    numeric = frame[["year", "mileage_km", "engine_capacity_cm3", "price_pln"]]
    brand_stats = (
        frame.groupby("brand", observed=True)["price_pln"]
        .agg(count="size", mean_price="mean", median_price="median")
        .sort_values("count", ascending=False)
    )
    fuel_stats = (
        frame.groupby("fuel_type", observed=True)["price_pln"]
        .agg(count="size", mean_price="mean", median_price="median")
        .sort_values("count", ascending=False)
    )
    corr = numeric.corr(numeric_only=True)

    return {
        "row_count": int(len(frame)),
        "brand_count": int(frame["brand"].nunique()),
        "model_count": int(frame["model"].nunique()),
        "fuel_vocabulary": sorted(frame["fuel_type"].astype(str).unique().tolist()),
        "price_describe": frame["price_pln"].describe().to_dict(),
        "top_brands": brand_stats.head(15).round(2).to_dict(orient="index"),
        "fuel_comparison": fuel_stats.round(2).to_dict(orient="index"),
        "numeric_correlation": corr.round(4).to_dict(),
        "sha256": None,
    }


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def generate_eda_figures(frame: pd.DataFrame, report_dir: Path | None = None) -> list[Path]:
    """Create the required basic EDA charts and return written file paths."""
    out_dir = Path(report_dir) if report_dir is not None else DEFAULT_REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    sns.set_theme(style="whitegrid", context="notebook")

    plt.figure(figsize=(8, 4.5))
    sns.histplot(frame["price_pln"], bins=60, kde=False, color="#2c5f7c")
    plt.title("Listing price distribution (PLN)")
    plt.xlabel("price_pln")
    plt.ylabel("count")
    path = out_dir / "price_distribution.png"
    _save_fig(path)
    written.append(path)

    top_brands = (
        frame.groupby("brand", observed=True)["price_pln"]
        .agg(count="size", median_price="median")
        .sort_values("count", ascending=False)
        .head(12)
        .reset_index()
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(data=top_brands, x="brand", y="median_price", color="#2c5f7c")
    plt.title("Median listing price by top brands")
    plt.xlabel("brand")
    plt.ylabel("median price_pln")
    plt.xticks(rotation=35, ha="right")
    path = out_dir / "brand_median_price.png"
    _save_fig(path)
    written.append(path)

    sample = frame.sample(n=min(8000, len(frame)), random_state=42)
    plt.figure(figsize=(8, 4.5))
    sns.scatterplot(
        data=sample,
        x="year",
        y="price_pln",
        s=12,
        alpha=0.35,
        color="#2c5f7c",
        edgecolor=None,
    )
    plt.title("Price vs production year (sample)")
    plt.xlabel("year")
    plt.ylabel("price_pln")
    path = out_dir / "price_vs_year.png"
    _save_fig(path)
    written.append(path)

    plt.figure(figsize=(8, 4.5))
    sns.scatterplot(
        data=sample,
        x="mileage_km",
        y="price_pln",
        s=12,
        alpha=0.35,
        color="#2c5f7c",
        edgecolor=None,
    )
    plt.title("Price vs mileage (sample)")
    plt.xlabel("mileage_km")
    plt.ylabel("price_pln")
    path = out_dir / "price_vs_mileage.png"
    _save_fig(path)
    written.append(path)

    fuel_order = (
        frame.groupby("fuel_type", observed=True)["price_pln"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(
        data=frame,
        x="fuel_type",
        y="price_pln",
        order=fuel_order,
        showfliers=False,
        color="#9db7c6",
    )
    plt.title("Price by fuel type")
    plt.xlabel("fuel_type")
    plt.ylabel("price_pln")
    plt.xticks(rotation=20, ha="right")
    path = out_dir / "price_by_fuel.png"
    _save_fig(path)
    written.append(path)

    corr = frame[["year", "mileage_km", "engine_capacity_cm3", "price_pln"]].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1, square=True)
    plt.title("Numeric feature correlations")
    path = out_dir / "numeric_correlation.png"
    _save_fig(path)
    written.append(path)

    return written


def write_eda_summary(
    frame: pd.DataFrame,
    report_dir: Path | None = None,
    clean_path: Path | None = None,
) -> Path:
    """Write a short Markdown EDA summary next to the generated figures."""
    out_dir = Path(report_dir) if report_dir is not None else DEFAULT_REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_clean_cars(frame)
    source = Path(clean_path) if clean_path is not None else DEFAULT_CLEAN_PATH
    if source.is_file():
        summary["sha256"] = sha256_file(source)

    lines = [
        "# EDA summary — cleaned Car Prices Poland",
        "",
        "This report uses the cleaned training-ready CSV only. Prices are historical",
        "listing prices in PLN from the January 2022 collection window.",
        "",
        f"- Rows: `{summary['row_count']}`",
        f"- Brands: `{summary['brand_count']}`",
        f"- Models: `{summary['model_count']}`",
        f"- Fuel vocabulary: `{', '.join(summary['fuel_vocabulary'])}`",
        f"- Clean CSV SHA-256: `{summary['sha256']}`",
        "",
        "## Price distribution",
        "",
        "See `price_distribution.png`. Central tendency from cleaned data:",
        "",
    ]
    price = summary["price_describe"]
    lines.extend(
        [
            f"- mean: `{price.get('mean'):.2f}`",
            f"- std: `{price.get('std'):.2f}`",
            (
                f"- min / 50% / max: `{price.get('min'):.2f}` / "
                f"`{price.get('50%'):.2f}` / `{price.get('max'):.2f}`"
            ),
            "",
            "## Brand statistics",
            "",
            "See `brand_median_price.png` for the most frequent brands.",
            "",
            "## Price vs year and mileage",
            "",
            "See `price_vs_year.png` and `price_vs_mileage.png` (8k-row sample, seed 42).",
            "Newer cars and lower mileage tend to list higher, with wide residual spread.",
            "",
            "## Fuel comparison",
            "",
            "See `price_by_fuel.png`. Counts and median prices:",
            "",
        ]
    )
    for fuel, stats in summary["fuel_comparison"].items():
        lines.append(
            f"- `{fuel}`: n=`{int(stats['count'])}`, "
            f"median=`{stats['median_price']:.2f}`, mean=`{stats['mean_price']:.2f}`"
        )
    lines.extend(
        [
            "",
            "## Numeric correlations",
            "",
            "See `numeric_correlation.png`.",
            "",
            "## Notes for modeling",
            "",
            "- Categories were normalized during cleaning; do not invent missing fuels.",
            "- Electric vehicles may legitimately have `engine_capacity_cm3 = 0`.",
            "- Duplicate exact feature/target rows were removed; repeated listings without",
            "  a stable vehicle ID may still remain.",
            "",
        ]
    )

    path = out_dir / "eda_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_eda(
    clean_path: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, object]:
    """Load cleaned data, write figures and a short Markdown summary."""
    frame = load_clean_cars(clean_path)
    figures = generate_eda_figures(frame, report_dir)
    summary_path = write_eda_summary(frame, report_dir, clean_path=clean_path)
    payload = summarize_clean_cars(frame)
    source = Path(clean_path) if clean_path is not None else DEFAULT_CLEAN_PATH
    if source.is_file():
        payload["sha256"] = sha256_file(source)
    payload["figures"] = [str(path) for path in figures]
    payload["summary_path"] = str(summary_path)
    return payload
