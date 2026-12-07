import math


def test_metric_schema_and_evaluation(metrics):
    assert type(metrics["schema_version"]) is int
    assert metrics["schema_version"] == 1
    assert isinstance(metrics["model_version"], str) and metrics["model_version"]
    assert "SYNTHETIC" in metrics["fixture_notice"]
    assert metrics["selection_metric"] == "mae"
    assert metrics["evaluation"] == {
        "random_state": 42,
        "test_size": 0.2,
        "validation": "3-fold CV on training partition",
        "test": "held-out 20%",
    }
    models = metrics["models"]
    assert models
    names = [model["name"] for model in models]
    assert all(isinstance(name, str) and name.strip() for name in names)
    assert len(set(names)) == len(names)
    assert metrics["best_model"] in names
    for model in models:
        for split in ("validation", "test"):
            result = model[split]
            assert set(result) == {"mae", "rmse", "r2"}
            for value in result.values():
                assert type(value) in (int, float) and math.isfinite(value)
            assert result["mae"] >= 0
            assert result["rmse"] >= 0
            assert result["r2"] <= 1
    selected = min(models, key=lambda model: model["validation"]["mae"])
    assert metrics["best_model"] == selected["name"]


def test_artifact_versions_match(metadata, metrics):
    assert metadata["schema_version"] == metrics["schema_version"] == 1
    assert metadata["model_version"] == metrics["model_version"]
    assert metadata["artifact_versions"] == dict.fromkeys(
        ("model.joblib", "metrics.json", "metadata.json"), metadata["model_version"]
    )
