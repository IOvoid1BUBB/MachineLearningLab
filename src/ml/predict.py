"""Lazy inference from a trusted local pipeline and matching JSON artifacts."""

import json
import math
from numbers import Integral
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.ml.preprocessing import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS
from src.ml.train import MODEL_DIR, library_versions, validate_provenance


def _reject_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def _load_artifacts(model_dir: Path) -> tuple[Pipeline, dict]:
    paths = {name: model_dir / name for name in ("model.joblib", "metrics.json", "metadata.json")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing trained artifact: {path}. Run the ML training command."
            )
    try:
        metadata = json.loads(
            paths["metadata.json"].read_text(encoding="utf-8"), parse_constant=_reject_constant
        )
        metrics = json.loads(
            paths["metrics.json"].read_text(encoding="utf-8"), parse_constant=_reject_constant
        )
        _validate_artifacts(metadata, metrics)
        pipeline = joblib.load(paths["model.joblib"])
        if not isinstance(pipeline, Pipeline):
            raise ValueError("model.joblib must contain a complete sklearn Pipeline.")
        check_is_fitted(pipeline)
        if (
            getattr(pipeline, "schema_version_", None) != 1
            or getattr(pipeline, "model_version_", None) != metadata["model_version"]
        ):
            raise ValueError("Pipeline identity differs from JSON artifact versions.")
        if list(pipeline.feature_names_in_) != FEATURE_COLUMNS:
            raise ValueError("Pipeline feature schema is incompatible.")
        return pipeline, metadata
    except Exception as error:
        raise RuntimeError(f"Incompatible or corrupt ML artifacts: {error}") from error


def _validate_artifacts(metadata: dict, metrics: dict) -> None:
    version = metadata["model_version"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing model version.")
    if any(
        type(doc["schema_version"]) is not int or doc["schema_version"] != 1
        for doc in (metadata, metrics)
    ):
        raise ValueError("Unsupported artifact schema version.")
    if metrics["model_version"] != version or metadata["artifact_versions"] != dict.fromkeys(
        ["model.joblib", "metrics.json", "metadata.json"], version
    ):
        raise ValueError("Artifact versions do not match.")
    if metadata["features"] != FEATURE_COLUMNS or metadata["currency"] != "PLN":
        raise ValueError("Incompatible feature schema or currency.")
    versions = metadata["library_versions"]
    for name, installed in library_versions().items():
        # Python patch releases share a pickle ABI; scientific package versions must match exactly.
        expected = versions[name]
        if (
            expected.split(".")[:2] != installed.split(".")[:2]
            if name == "python"
            else expected != installed
        ):
            raise ValueError(f"Library version mismatch for {name}: {expected} != {installed}.")
    validate_provenance(metadata["dataset"])
    dataset = metadata["dataset"]
    if not dataset["synthetic"]:
        digest = dataset["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid dataset SHA-256.")
        if type(dataset["row_count"]) is not int or dataset["row_count"] <= 0:
            raise ValueError("Invalid dataset row count.")
    categories = metadata["categories"]
    if set(categories) != set(CATEGORICAL_COLUMNS):
        raise ValueError("Invalid categorical schema.")
    for values in categories.values():
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(v, str) and v.strip() for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("Invalid category vocabulary.")
    mapping = metadata["brand_model_mapping"]
    if set(mapping) != set(categories["brand"]):
        raise ValueError("Brand mapping does not match categories.")
    for values in mapping.values():
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(v, str) and v.strip() for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("Invalid brand/model mapping.")
    if set().union(*(set(values) for values in mapping.values())) != set(categories["model"]):
        raise ValueError("Model mapping does not match categories.")
    ranges = metadata["input_ranges"]
    if set(ranges) != set(NUMERIC_COLUMNS):
        raise ValueError("Invalid numeric schema.")
    for column, bounds in ranges.items():
        if (
            set(bounds) != {"min", "max"}
            or any(type(v) is not int for v in bounds.values())
            or not 0 <= bounds["min"] <= bounds["max"]
        ):
            raise ValueError(f"Invalid input range: {column}.")
    if ranges["year"]["min"] <= 0 or ranges["year"]["max"] > int(dataset["collected_to"][:4]):
        raise ValueError("Year range conflicts with collection coverage.")
    if metrics["selection_metric"] != "mae" or metrics["evaluation"] != {
        "random_state": 42,
        "test_size": 0.2,
        "validation": "3-fold CV on training partition",
        "test": "held-out 20%",
    }:
        raise ValueError("Incompatible evaluation protocol.")
    names = [entry["name"] for entry in metrics["models"]]
    if (
        not names
        or not all(isinstance(n, str) and n.strip() for n in names)
        or len(set(names)) != len(names)
        or metrics["best_model"] not in names
    ):
        raise ValueError("Invalid model comparison.")
    for entry in metrics["models"]:
        for split in ("validation", "test"):
            result = entry[split]
            for key in ("mae", "rmse", "r2"):
                value = result[key]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Metrics must be finite numbers.")
            if result["mae"] < 0 or result["rmse"] < 0 or result["r2"] > 1:
                raise ValueError("Invalid metric range.")
            if "mse" in result and (
                type(result["mse"]) not in (int, float)
                or not math.isfinite(result["mse"])
                or result["mse"] < 0
            ):
                raise ValueError("Invalid MSE.")
    if (
        metrics["best_model"]
        != min(metrics["models"], key=lambda x: x["validation"]["mae"])["name"]
    ):
        raise ValueError("Selected model does not minimize validation MAE.")


def _validate_input(car_data: dict, metadata: dict | None = None) -> None:
    if not isinstance(car_data, dict) or set(car_data) != set(FEATURE_COLUMNS):
        raise ValueError("Provide exactly the six vehicle features, excluding price_pln.")
    for column in CATEGORICAL_COLUMNS:
        value = car_data[column]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{column} must be a nonempty string.")
    for column in NUMERIC_COLUMNS:
        value = car_data[column]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{column} must be an integer; booleans are not accepted.")
        if value < (1 if column == "year" else 0):
            raise ValueError(f"Invalid {column} value.")
    if car_data["engine_capacity_cm3"] == 0 and car_data["fuel_type"] != "Electric":
        raise ValueError("Zero displacement is allowed only for Electric vehicles.")
    if metadata is not None:
        for column in CATEGORICAL_COLUMNS:
            if car_data[column] not in metadata["categories"][column]:
                raise ValueError(f"Unknown {column}; select a value present in training metadata.")
        if car_data["model"] not in metadata["brand_model_mapping"][car_data["brand"]]:
            raise ValueError("The model does not belong to the selected brand.")
        for column in NUMERIC_COLUMNS:
            bounds = metadata["input_ranges"][column]
            if not bounds["min"] <= car_data[column] <= bounds["max"]:
                raise ValueError(f"{column} is outside the observed training range.")


def predict_price(car_data: dict) -> float:
    """Estimate a historical listing price in PLN using contract-valid inputs.

    Artifacts are loaded per call, so retraining needs no explicit cache invalidation.
    Unknown categories are rejected here by the shared contract; the fitted encoder
    can still handle unseen categories in holdout evaluation.
    """
    _validate_input(car_data)
    pipeline, metadata = _load_artifacts(MODEL_DIR)
    _validate_input(car_data, metadata)
    try:
        result = float(pipeline.predict(pd.DataFrame([car_data], columns=FEATURE_COLUMNS))[0])
    except Exception as error:
        raise RuntimeError(f"The saved pipeline could not predict: {error}") from error
    if not math.isfinite(result) or result <= 0:
        raise RuntimeError("The model returned a nonfinite or nonpositive price.")
    return result
