import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml import predict
from src.ml.preprocessing import FEATURE_COLUMNS, split_dataset


@pytest.fixture
def prediction_setup(trained_artifacts, frame, monkeypatch):
    root, _ = trained_artifacts
    monkeypatch.setattr(predict, "MODEL_DIR", root / "models")
    train, _ = split_dataset(frame)
    car = frame.iloc[train[0]][FEATURE_COLUMNS].to_dict()
    return root, car


def test_prediction_float_and_independent_of_cwd(prediction_setup, tmp_path, monkeypatch):
    root, car = prediction_setup
    monkeypatch.chdir(tmp_path)
    price = predict.predict_price(car)
    assert type(price) is float and np.isfinite(price) and price > 0
    expected = joblib.load(root / "models/model.joblib").predict(
        pd.DataFrame([car], columns=FEATURE_COLUMNS)
    )[0]
    assert price == pytest.approx(expected, rel=1e-10, abs=1e-8)


@pytest.mark.parametrize(
    "column,value",
    [
        ("year", True),
        ("year", "2018"),
        ("year", 2018.5),
        ("year", None),
        ("year", float("inf")),
        ("year", 0),
        ("mileage_km", -1),
        ("mileage_km", float("nan")),
        ("engine_capacity_cm3", -1),
        ("brand", ""),
        ("model", 123),
        ("fuel_type", None),
    ],
)
def test_invalid_types_and_values(prediction_setup, column, value):
    _, car = prediction_setup
    car[column] = value
    with pytest.raises(ValueError):
        predict.predict_price(car)


def test_missing_and_extra_fields(prediction_setup):
    _, car = prediction_setup
    with pytest.raises(ValueError):
        predict.predict_price({k: v for k, v in car.items() if k != "year"})
    with pytest.raises(ValueError):
        predict.predict_price({**car, "price_pln": 10000})


def test_unknown_category_rejected_by_public_contract_but_pipeline_handles_it(prediction_setup):
    root, car = prediction_setup
    car["brand"] = "Unknown brand"
    with pytest.raises(ValueError, match="Unknown brand"):
        predict.predict_price(car)
    pipeline, _ = predict._load_artifacts(root / "models")
    assert np.isfinite(pipeline.predict(pd.DataFrame([car], columns=FEATURE_COLUMNS))).all()


def test_range_mapping_and_displacement_validation(prediction_setup):
    root, car = prediction_setup
    with pytest.raises(ValueError, match="range"):
        predict.predict_price({**car, "year": 9999})
    _, metadata = predict._load_artifacts(root / "models")
    incompatible = next(
        (brand, model)
        for brand, models in metadata["brand_model_mapping"].items()
        for model in metadata["categories"]["model"]
        if model not in models
    )
    with pytest.raises(ValueError, match="belong"):
        predict.predict_price({**car, "brand": incompatible[0], "model": incompatible[1]})
    with pytest.raises(ValueError, match="Electric"):
        predict.predict_price({**car, "fuel_type": "Gasoline", "engine_capacity_cm3": 0})


def test_missing_model_has_clear_error(prediction_setup, tmp_path, monkeypatch):
    _, car = prediction_setup
    monkeypatch.setattr(predict, "MODEL_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing trained artifact"):
        predict.predict_price(car)


@pytest.mark.parametrize("damage", ["version", "schema", "library", "nan", "binary", "identity"])
def test_corrupt_or_incompatible_artifacts(prediction_setup, tmp_path, monkeypatch, damage):
    root, car = prediction_setup
    destination = tmp_path / "models"
    shutil.copytree(root / "models", destination)
    monkeypatch.setattr(predict, "MODEL_DIR", destination)
    path = destination / "metadata.json"
    metadata = json.loads(path.read_text())
    if damage == "version":
        metadata["model_version"] = "mismatched"
    elif damage == "schema":
        metadata["schema_version"] = 999
    elif damage == "library":
        metadata["library_versions"]["scikit-learn"] = "0.0.0"
    elif damage == "nan":
        metadata["input_ranges"]["year"]["max"] = float("nan")
    elif damage == "binary":
        (destination / "model.joblib").write_bytes(b"corrupt")
    elif damage == "identity":
        pipeline = joblib.load(destination / "model.joblib")
        pipeline.model_version_ = "mismatch"
        joblib.dump(pipeline, destination / "model.joblib")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifacts"):
        predict.predict_price(car)


def test_reloading_detects_replaced_artifacts(prediction_setup, tmp_path, monkeypatch):
    root, car = prediction_setup
    destination = tmp_path / "models"
    shutil.copytree(root / "models", destination)
    monkeypatch.setattr(predict, "MODEL_DIR", destination)
    assert predict.predict_price(car) > 0
    (destination / "model.joblib").write_bytes(b"replaced")
    with pytest.raises(RuntimeError):
        predict.predict_price(car)


@pytest.mark.parametrize("value", [-1.0, 0.0, float("nan"), float("inf")])
def test_invalid_model_output_is_rejected(prediction_setup, monkeypatch, value):
    root, car = prediction_setup
    pipeline, metadata = predict._load_artifacts(root / "models")
    monkeypatch.setattr(pipeline, "predict", lambda features: [value])
    monkeypatch.setattr(predict, "_load_artifacts", lambda directory: (pipeline, metadata))
    with pytest.raises(RuntimeError, match="price"):
        predict.predict_price(car)
