import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.ml.evaluate import regression_metrics, select_best_model
from src.ml.predict import _load_artifacts
from src.ml.preprocessing import FEATURE_COLUMNS, split_dataset
from src.ml.train import MODEL_DIR, build_models, train_experiment


def test_metrics_have_known_values():
    result = regression_metrics([1, 3], [2, 2])
    assert result == {"mae": 1.0, "mse": 1.0, "rmse": 1.0, "r2": 0.0}


def test_selection_ignores_test_scores():
    models = [
        {"name": "first", "validation": {"mae": 10}, "test": {"mae": 100}},
        {"name": "second", "validation": {"mae": 20}, "test": {"mae": 1}},
    ]
    assert select_best_model(models) == "first"
    models[1]["validation"]["mae"] = 10
    assert select_best_model(models) == "first"


def test_all_five_pipelines_fit_reproducibly(frame):
    candidates = build_models()
    assert set(candidates) == {
        "dummy",
        "linear_regression",
        "decision_tree",
        "random_forest",
        "gradient_boosting",
    }
    for pipeline in candidates.values():
        assert isinstance(pipeline, Pipeline)
        first = clone(pipeline).fit(frame[FEATURE_COLUMNS], frame["price_pln"])
        second = clone(pipeline).fit(frame[FEATURE_COLUMNS], frame["price_pln"])
        np.testing.assert_allclose(first.predict(frame), second.predict(frame))


def test_export_contract_training_only_metadata_and_plots(trained_artifacts, frame, fixtures_dir):
    root, metrics = trained_artifacts
    pipeline, metadata = _load_artifacts(root / "models")
    assert metrics["schema_version"] == metadata["schema_version"] == pipeline.schema_version_ == 1
    assert metrics["model_version"] == metadata["model_version"] == pipeline.model_version_
    assert metadata["features"] == FEATURE_COLUMNS
    assert metadata["currency"] == "PLN"
    assert len(metrics["models"]) == 5
    assert metrics["best_model"] == select_best_model(metrics["models"])
    train, _ = split_dataset(frame)
    training = frame.iloc[train]
    for column, categories in metadata["categories"].items():
        assert categories == sorted(training[column].unique().tolist())
    for brand, models in metadata["brand_model_mapping"].items():
        assert models == sorted(training.loc[training["brand"] == brand, "model"].unique())
    for column, bounds in metadata["input_ranges"].items():
        assert bounds == {"min": int(training[column].min()), "max": int(training[column].max())}
    for model in metrics["models"]:
        for split in ("validation", "test"):
            assert set(model[split]) == {"mae", "mse", "rmse", "r2"}
            assert all(np.isfinite(v) for v in model[split].values())
    assert (
        metadata["dataset"]["sha256"]
        == hashlib.sha256((fixtures_dir / "sample_cars.csv").read_bytes()).hexdigest()
    )
    assert metadata["dataset"]["synthetic"] is True
    assert metadata["artifact_versions"] == dict.fromkeys(
        ["model.joblib", "metrics.json", "metadata.json"], metadata["model_version"]
    )
    for name in ["model_comparison.png", "residuals.png"]:
        assert (root / "reports" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    experiment = json.loads((root / "reports/experiment.json").read_text())
    assert experiment["row_counts"]["total"] == len(frame)
    assert experiment["synthetic"] is True


def test_serialization_round_trip(trained_artifacts, frame, tmp_path):
    root, _ = trained_artifacts
    pipeline, _ = _load_artifacts(root / "models")
    predictions = pipeline.predict(frame[FEATURE_COLUMNS])
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(pipeline, path)
    np.testing.assert_allclose(
        joblib.load(path).predict(frame[FEATURE_COLUMNS]), predictions, rtol=1e-10, atol=1e-8
    )


def test_full_experiment_reproducible(trained_artifacts, fixtures_dir, tmp_path):
    root, original = trained_artifacts
    provenance = json.loads((root / "models/metadata.json").read_text())["dataset"]
    repeated = train_experiment(
        fixtures_dir / "sample_cars.csv",
        provenance,
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
    )
    assert repeated["models"] == original["models"]
    assert repeated["best_model"] == original["best_model"]


def test_synthetic_artifacts_cannot_use_production_paths(metadata, fixtures_dir, tmp_path):
    with pytest.raises(ValueError, match="temporary"):
        train_experiment(
            fixtures_dir / "sample_cars.csv",
            metadata["dataset"],
            model_dir=MODEL_DIR,
            report_dir=tmp_path,
        )


def test_real_provenance_must_be_complete(metadata, fixtures_dir, tmp_path):
    provenance = {**metadata["dataset"], "synthetic": False}
    with pytest.raises(ValueError, match="license"):
        train_experiment(
            fixtures_dir / "sample_cars.csv", provenance, model_dir=tmp_path, report_dir=tmp_path
        )


def test_provenance_hash_mismatch_is_rejected(metadata, fixtures_dir, tmp_path):
    provenance = {**metadata["dataset"], "sha256": "0" * 64}
    with pytest.raises(ValueError, match="sha256"):
        train_experiment(
            fixtures_dir / "sample_cars.csv",
            provenance,
            model_dir=tmp_path / "models",
            report_dir=tmp_path / "reports",
        )
