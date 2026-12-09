"""Exercise module boundaries using synthetic data and temporary artifacts only."""

import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data.cleaner import COLUMN_MAP, clean_cars, export_clean_cars
from src.ml import predict
from src.ml.preprocessing import FEATURE_COLUMNS, split_dataset, validate_dataset
from src.ml.train import train_experiment
from src.ui.validation import validate_car_data


@pytest.fixture(scope="module")
def integrated_bundle(fixtures_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("integration-smoke")
    fixture = pd.read_csv(fixtures_dir / "sample_cars.csv")
    raw = fixture.rename(columns={clean: source for source, clean in COLUMN_MAP.items()})
    cleaned, audit = clean_cars(raw)
    path = export_clean_cars(cleaned, root / "cars_clean.csv", report=audit)
    validate_dataset(pd.read_csv(path))
    provenance = json.loads((fixtures_dir / "sample_metadata.json").read_text())["dataset"]
    metrics = train_experiment(
        path, provenance, model_dir=root / "models", report_dir=root / "reports"
    )
    train, _ = split_dataset(cleaned)
    car = cleaned.iloc[train[0]][FEATURE_COLUMNS].to_dict()
    return root, car, metrics


def test_clean_export_training_prediction_and_ui_contract(integrated_bundle, monkeypatch):
    root, car, metrics = integrated_bundle
    monkeypatch.setattr(predict, "MODEL_DIR", root / "models")
    pipeline, metadata = predict._load_artifacts(root / "models")
    normalized = validate_car_data(car, metadata)
    actual = predict.predict_price(normalized)
    expected = pipeline.predict(pd.DataFrame([normalized], columns=FEATURE_COLUMNS))[0]
    assert type(actual) is float and np.isfinite(actual) and actual > 0
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-8)
    assert metadata["model_version"] == metrics["model_version"] == pipeline.model_version_
    assert metadata["dataset"]["synthetic"] is True


def _render_trained_fixture(model_directory):
    import json
    from pathlib import Path

    from src.ml.predict import predict_price
    from src.ui.components import render_app

    directory = Path(model_directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    metrics = json.loads((directory / "metrics.json").read_text())
    render_app(metadata, metrics, predict_price)


def test_form_submits_to_serialized_pipeline(integrated_bundle, monkeypatch):
    root, car, _ = integrated_bundle
    monkeypatch.setattr(predict, "MODEL_DIR", root / "models")
    expected = predict.predict_price(car)
    ui = AppTest.from_function(_render_trained_fixture, args=(str(root / "models"),)).run()
    ui.selectbox(key="brand").set_value(car["brand"]).run()
    ui.selectbox(key="model").set_value(car["model"])
    ui.selectbox(key="fuel_type").set_value(car["fuel_type"]).run()
    for field in ("year", "mileage_km", "engine_capacity_cm3"):
        ui.number_input(key=field).set_value(car[field])
    ui.button[0].click().run()
    assert not ui.exception
    assert not ui.error
    assert any(f"{expected:,.0f} zł".replace(",", " ") in item.value for item in ui.success)
    assert len(ui.dataframe[0].value) == 5


def _run_production_entry(model_directory):
    from pathlib import Path

    from app import main

    main(Path(model_directory))


def test_production_entry_rejects_trained_synthetic_bundle(integrated_bundle):
    root, _, _ = integrated_bundle
    ui = AppTest.from_function(_run_production_entry, args=(str(root / "models"),)).run()
    assert not ui.exception
    assert any("rzeczywistego zbioru" in item.value for item in ui.error)
    assert not ui.button
    assert not ui.success
    assert not ui.dataframe
