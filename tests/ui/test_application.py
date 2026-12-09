import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import load_real_artifacts
from src.ui.validation import compare_asking_price, validate_car_data

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _run_form(scenario="normal"):
    import json
    from pathlib import Path

    from src.ui.components import render_app

    fixtures = Path.cwd() / "tests" / "fixtures"
    metadata = json.loads((fixtures / "sample_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((fixtures / "sample_metrics.json").read_text(encoding="utf-8"))

    def predictor(car_data):
        if scenario == "missing_model":
            raise FileNotFoundError
        if scenario == "invalid_prediction":
            return float("nan")
        if scenario == "valid":
            assert car_data["brand"] == "BMW"
            assert car_data["engine_capacity_cm3"] > 0
        return 120_000.0

    render_app(metadata, metrics, predictor)


def _run_app_with_missing_artifacts(model_directory):
    from pathlib import Path

    import app

    app.main(Path(model_directory))


@pytest.fixture
def metadata():
    return json.loads((FIXTURES / "sample_metadata.json").read_text(encoding="utf-8"))


@pytest.fixture
def metrics():
    return json.loads((FIXTURES / "sample_metrics.json").read_text(encoding="utf-8"))


def test_car_validation_rejects_incompatible_fuel_and_engine(metadata):
    car = {
        "brand": "BMW",
        "model": "3 Series",
        "year": 2018,
        "mileage_km": 50000,
        "engine_capacity_cm3": 0,
        "fuel_type": "Gasoline",
    }
    with pytest.raises(ValueError, match="0 cm"):
        validate_car_data(car, metadata)


def test_comparison_uses_asking_price_as_percentage_base_and_handles_zero():
    assert compare_asking_price(120_000, 100_000) == {
        "difference_pln": 20_000,
        "difference_percent": 20,
    }
    with pytest.raises(ValueError, match="większa od 0"):
        compare_asking_price(120_000, 0)


def test_form_predicts_and_shows_comparison(metadata, metrics):
    app_test = AppTest.from_function(_run_form).run()
    app_test.checkbox(key="compare_asking_price").set_value(True).run()
    app_test.number_input(key="asking_price_pln").set_value(100_000.0)
    app_test.button[0].click().run()

    assert any("120 000 zł" in item.value for item in app_test.success)
    assert any("20 000 zł (20.0%) powyżej" in item.value for item in app_test.markdown)
    assert any("historyczną cenę ofertową" in item.value for item in app_test.info)
    assert len(app_test.dataframe) == 1


def test_form_displays_actionable_zero_asking_price_error(metadata, metrics):
    app_test = AppTest.from_function(_run_form).run()
    app_test.checkbox(key="compare_asking_price").set_value(True).run()
    app_test.button[0].click().run()

    assert any("większą od 0 zł" in item.value for item in app_test.error)


def test_form_translates_missing_model_error(metadata, metrics):
    app_test = AppTest.from_function(_run_form, args=("missing_model",)).run()
    app_test.button[0].click().run()

    assert any("Brakuje pliku modelu" in item.value for item in app_test.error)


def test_form_translates_invalid_prediction(metadata, metrics):
    app_test = AppTest.from_function(_run_form, args=("invalid_prediction",)).run()
    app_test.button[0].click().run()

    assert any("nieprawidłową cenę" in item.value for item in app_test.error)


def test_runtime_rejects_synthetic_fixtures(tmp_path, metadata, metrics):
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / "model.joblib").write_bytes(b"")

    with pytest.raises(RuntimeError, match="rzeczywistego zbioru"):
        load_real_artifacts(tmp_path)


def test_runtime_reports_missing_artifacts_in_polish(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_real_artifacts(tmp_path)


@pytest.mark.parametrize("missing_name", ["model.joblib", "metadata.json", "metrics.json"])
def test_app_startup_stops_without_required_artifacts(tmp_path, missing_name):
    for name in ("model.joblib", "metadata.json", "metrics.json"):
        if name != missing_name:
            (tmp_path / name).write_bytes(b"{}")
    app_test = AppTest.from_function(_run_app_with_missing_artifacts, args=(str(tmp_path),)).run()
    assert not app_test.exception
    assert any("Nie znaleziono wymaganych artefaktów" in item.value for item in app_test.error)
    assert any(
        "python -m src.ml.train --data data/processed/cars_clean.csv" in item.value
        for item in app_test.code
    )
    assert not app_test.selectbox
    assert not app_test.number_input
    assert not app_test.button
    assert not app_test.dataframe
    assert not app_test.success


def test_app_startup_stops_with_corrupt_artifacts(tmp_path):
    for name in ("model.joblib", "metadata.json", "metrics.json"):
        (tmp_path / name).write_bytes(b"corrupt")
    app_test = AppTest.from_function(_run_app_with_missing_artifacts, args=(str(tmp_path),)).run()
    assert not app_test.exception
    assert any("Nie można uruchomić aplikacji" in item.value for item in app_test.error)
    assert not app_test.selectbox
    assert not app_test.button
    assert not app_test.dataframe


@pytest.mark.parametrize("failure", ["corrupt_pipeline", "incompatible_libraries"])
def test_app_startup_validates_pipeline_before_showing_form(tmp_path, metadata, metrics, failure):
    from src.ml.train import library_versions

    metadata.pop("fixture_notice", None)
    metrics.pop("fixture_notice", None)
    metadata["dataset"].update(
        synthetic=False,
        sha256="0" * 64,
        row_count=100,
        license="Test-only provenance for startup failure validation",
        downloaded_at="2026-12-09",
    )
    metadata["library_versions"] = library_versions()
    if failure == "incompatible_libraries":
        metadata["library_versions"]["scikit-learn"] = "0.0.0"
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / "model.joblib").write_bytes(b"corrupt pipeline")
    with pytest.raises(RuntimeError, match="Incompatible or corrupt ML artifacts"):
        load_real_artifacts(tmp_path)
    app_test = AppTest.from_function(_run_app_with_missing_artifacts, args=(str(tmp_path),)).run()
    assert not app_test.exception
    assert any("Nie można uruchomić aplikacji" in item.value for item in app_test.error)
    assert not app_test.selectbox
    assert not app_test.button
    assert not app_test.dataframe
