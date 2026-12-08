"""Run the fixed five-model experiment: python -m src.ml.train --help."""

import argparse
import hashlib
import io
import json
import platform
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.ml.evaluate import plot_results, regression_metrics, select_best_model
from src.ml.preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    build_preprocessor,
    feature_groups,
    split_dataset,
    validate_dataset,
    validation_folds,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "ml"


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def validate_provenance(provenance: dict) -> None:
    if not isinstance(provenance, dict):
        raise ValueError("Dataset provenance must be a JSON object.")
    for key in ["name", "source", "version", "collected_from", "collected_to", "limitations"]:
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise ValueError(f"Dataset provenance requires a nonempty {key}.")
    if type(provenance.get("synthetic")) is not bool:
        raise ValueError("Dataset provenance requires a boolean synthetic flag.")
    for key in ["collected_from", "collected_to"]:
        if date.fromisoformat(provenance[key]).isoformat() != provenance[key]:
            raise ValueError(f"{key} must use YYYY-MM-DD format.")
    if date.fromisoformat(provenance["collected_from"]) > date.fromisoformat(
        provenance["collected_to"]
    ):
        raise ValueError("Dataset collection dates are reversed.")
    if not provenance["synthetic"]:
        for key in ["license", "downloaded_at"]:
            if not isinstance(provenance.get(key), str) or not provenance[key].strip():
                raise ValueError(f"Real dataset provenance requires {key}.")
        datetime.fromisoformat(provenance["downloaded_at"].replace("Z", "+00:00"))


def build_models() -> dict[str, Pipeline]:
    estimators = {
        "dummy": DummyRegressor(strategy="median"),
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(
            max_depth=16, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
    }
    return {
        name: Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_numeric=name == "linear_regression")),
                ("regressor", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def build_metadata(features: pd.DataFrame, dataset: dict, version: str) -> dict:
    return {
        "schema_version": 1,
        "model_version": version,
        "features": FEATURE_COLUMNS,
        "categories": {
            column: sorted(features[column].unique().tolist()) for column in CATEGORICAL_COLUMNS
        },
        "brand_model_mapping": {
            brand: sorted(group["model"].unique().tolist())
            for brand, group in features.groupby("brand", sort=True)
        },
        "input_ranges": {
            column: {"min": int(features[column].min()), "max": int(features[column].max())}
            for column in NUMERIC_COLUMNS
        },
        "dataset": dataset,
        "currency": "PLN",
        "artifact_versions": dict.fromkeys(
            ["model.joblib", "metrics.json", "metadata.json"], version
        ),
        "library_versions": library_versions(),
    }


def write_json(path: Path, content: dict) -> None:
    path.write_text(
        json.dumps(content, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def train_experiment(
    data_path: Path,
    provenance: dict,
    *,
    model_dir: Path = MODEL_DIR,
    report_dir: Path = REPORT_DIR,
) -> dict:
    """Export only completed experiments; synthetic runs must use temporary destinations."""
    data_path, model_dir, report_dir = map(Path, (data_path, model_dir, report_dir))
    validate_provenance(provenance)
    if provenance["synthetic"] and (
        model_dir.resolve() == MODEL_DIR.resolve() or report_dir.resolve() == REPORT_DIR.resolve()
    ):
        raise ValueError("Synthetic experiments require temporary model and report directories.")
    raw = data_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8")
    validate_dataset(frame)
    if frame["year"].max() > date.fromisoformat(provenance["collected_to"]).year:
        raise ValueError("Production year exceeds dataset collection coverage.")
    for key, actual in [("sha256", digest), ("row_count", len(frame))]:
        if key in provenance and provenance[key] != actual:
            raise ValueError(f"Dataset {key} does not match provenance.")
    dataset = {**provenance, "sha256": digest, "row_count": len(frame)}
    comparison = compare_models(frame)
    return export_experiment(frame, dataset, comparison, model_dir=model_dir, report_dir=report_dir)


def compare_models(frame: pd.DataFrame) -> dict:
    """Run fixed training and evaluation independently of artifact publication."""
    validate_dataset(frame)
    train_indices, test_indices = split_dataset(frame)
    training, testing = frame.iloc[train_indices], frame.iloc[test_indices]
    x_train, y_train = training[FEATURE_COLUMNS], training[TARGET_COLUMN]
    x_test, y_test = testing[FEATURE_COLUMNS], testing[TARGET_COLUMN]
    folds = validation_folds(x_train)
    candidates = build_models()
    results = []
    for name, pipeline in candidates.items():
        print(f"Cross-validating {name} (3 folds)...", file=sys.stderr, flush=True)
        fold_results = []
        for fit_indices, valid_indices in folds:
            fitted = clone(pipeline).fit(x_train.iloc[fit_indices], y_train.iloc[fit_indices])
            fold_results.append(
                regression_metrics(
                    y_train.iloc[valid_indices], fitted.predict(x_train.iloc[valid_indices])
                )
            )
        results.append(
            {
                "name": name,
                "validation": {
                    key: float(np.mean([result[key] for result in fold_results]))
                    for key in fold_results[0]
                },
            }
        )
    best_model = select_best_model(results)
    print(f"Selected on validation MAE: {best_model}", file=sys.stderr, flush=True)
    # Freeze selection before fitting the full training partition and touching the test set.
    selected_pipeline = None
    selected_predictions = None
    for result in results:
        print(f"Fitting and evaluating {result['name']}...", file=sys.stderr, flush=True)
        fitted = candidates[result["name"]].fit(x_train, y_train)
        predictions = fitted.predict(x_test)
        result["test"] = regression_metrics(y_test, predictions)
        if result["name"] == best_model:
            selected_pipeline, selected_predictions = fitted, predictions
    return {
        "best_model": best_model,
        "models": results,
        "pipeline": selected_pipeline,
        "predictions": selected_predictions,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "folds": folds,
        "model_parameters": {
            name: pipeline.named_steps["regressor"].get_params()
            for name, pipeline in candidates.items()
        },
    }


def export_experiment(
    frame: pd.DataFrame,
    dataset: dict,
    comparison: dict,
    *,
    model_dir: Path,
    report_dir: Path,
) -> dict:
    """Publish a completed comparison only with validated dataset provenance."""
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    validate_provenance(dataset)
    validate_dataset(frame)
    if dataset["row_count"] != len(frame):
        raise ValueError("Dataset row_count does not match the frame being exported.")
    if frame["year"].max() > date.fromisoformat(dataset["collected_to"]).year:
        raise ValueError("Production year exceeds dataset collection coverage.")
    if dataset["synthetic"] and (
        model_dir.resolve() == MODEL_DIR.resolve() or report_dir.resolve() == REPORT_DIR.resolve()
    ):
        raise ValueError("Synthetic experiments require temporary model and report directories.")
    digest = dataset["sha256"]
    results = comparison["models"]
    best_model = comparison["best_model"]
    selected_pipeline = comparison["pipeline"]
    selected_predictions = comparison["predictions"]
    train_indices, test_indices = comparison["train_indices"], comparison["test_indices"]
    folds = comparison["folds"]
    training, testing = frame.iloc[train_indices], frame.iloc[test_indices]
    x_train, y_test = training[FEATURE_COLUMNS], testing[TARGET_COLUMN]
    version = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + digest[:12]
    metrics = {
        "schema_version": 1,
        "model_version": version,
        "best_model": best_model,
        "selection_metric": "mae",
        "evaluation": {
            "random_state": RANDOM_STATE,
            "test_size": 0.2,
            "validation": "3-fold CV on training partition",
            "test": "held-out 20%",
        },
        "models": [
            {
                "name": result["name"],
                **{
                    split: {key: value for key, value in result[split].items() if key != "mse"}
                    for split in ("validation", "test")
                },
            }
            for result in results
        ],
    }
    metadata = build_metadata(x_train, dataset, version)
    experiment = {
        "model_version": version,
        "models": results,
        "dataset_sha256": digest,
        "synthetic": dataset["synthetic"],
        "random_state": RANDOM_STATE,
        "selection": "Minimum arithmetic mean training CV MAE; ties use candidate order",
        "split": "Seeded 80/20 group shuffle; shuffled 3-fold KFold over training groups",
        "grouping": "Identical six-feature tuples; price excluded; no vehicle identifier available",
        "row_counts": {"total": len(frame), "train": len(training), "test": len(testing)},
        "group_counts": {
            "total": len(np.unique(feature_groups(frame))),
            "train": len(np.unique(feature_groups(x_train))),
        },
        "duplicate_feature_rows": len(frame) - len(np.unique(feature_groups(frame))),
        "train_row_indices": train_indices.tolist(),
        "test_row_indices": test_indices.tolist(),
        "cv_validation_row_indices": [train_indices[valid].tolist() for _, valid in folds],
        "model_parameters": comparison["model_parameters"],
        "library_versions": library_versions(),
        "interpretation": (
            "Historical listing prices in PLN, not current market or transaction prices"
        ),
    }
    selected_pipeline.model_version_ = version
    selected_pipeline.schema_version_ = 1
    # Serialize JSON in memory first so invalid numbers cannot publish partial result documents.
    for document in (metrics, metadata, experiment):
        json.dumps(document, allow_nan=False)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_results(metrics, y_test, selected_predictions, report_dir)
    joblib.dump(selected_pipeline, model_dir / "model.joblib")
    write_json(model_dir / "metrics.json", metrics)
    write_json(model_dir / "metadata.json", metadata)
    write_json(report_dir / "experiment.json", experiment)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/processed/cars_clean.csv")
    parser.add_argument(
        "--provenance",
        type=Path,
        help=(
            "Verified provenance JSON "
            "(default: CSV sidecar, then reports/ml/dataset_provenance.json)"
        ),
    )
    args = parser.parse_args()
    try:
        if not args.data.is_file():
            raise FileNotFoundError(f"Cleaned dataset is not available: {args.data}")
        provenance_path = args.provenance or args.data.with_suffix(".provenance.json")
        if args.provenance is None and not provenance_path.is_file():
            provenance_path = REPORT_DIR / "dataset_provenance.json"
        if not provenance_path.is_file():
            raise FileNotFoundError(f"Verified dataset provenance is required: {provenance_path}")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        result = train_experiment(args.data, provenance)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
