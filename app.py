"""Entry point for the local Polish Streamlit application."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.ui.components import render_app

MODEL_DIR = Path(__file__).parent / "models"


def load_real_artifacts(model_dir: Path = MODEL_DIR) -> tuple[dict, dict]:
    """Load and validate real, mutually compatible metadata and metrics."""
    metadata_path = model_dir / "metadata.json"
    metrics_path = model_dir / "metrics.json"
    pipeline_path = model_dir / "model.joblib"
    for path in (metadata_path, metrics_path, pipeline_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not isinstance(metrics, dict):
            raise ValueError("JSON plików artefaktów musi zawierać obiekt.")
        if (
            type(metadata.get("schema_version")) is not int
            or type(metrics.get("schema_version")) is not int
            or metadata["schema_version"] != 1
            or metrics["schema_version"] != 1
        ):
            raise ValueError("Nieobsługiwana wersja schematu artefaktów.")
        model_version = metadata.get("model_version")
        if not model_version or metrics.get("model_version") != model_version:
            raise ValueError("Metadane i metryki pochodzą z różnych wersji modelu.")
        dataset = metadata.get("dataset")
        if not isinstance(dataset, dict) or dataset.get("synthetic") is not False:
            raise ValueError("Metadane nie potwierdzają użycia rzeczywistego zbioru danych.")
        if "fixture_notice" in metadata or "fixture_notice" in metrics:
            raise ValueError("Wykryto syntetyczny artefakt testowy.")
        expected_versions = {
            "model.joblib": model_version,
            "metrics.json": model_version,
            "metadata.json": model_version,
        }
        if metadata.get("artifact_versions") != expected_versions:
            raise ValueError("Wersje zapisanych artefaktów są niezgodne.")
        model_results = metrics.get("models")
        if (
            not isinstance(model_results, list)
            or not model_results
            or any(not isinstance(item, dict) for item in model_results)
            or metrics.get("best_model") not in {item.get("name") for item in model_results}
        ):
            raise ValueError("Plik metryk jest niekompletny lub niezgodny ze schematem.")
        required_metadata = (
            "categories",
            "brand_model_mapping",
            "input_ranges",
            "dataset",
        )
        if any(key not in metadata for key in required_metadata):
            raise ValueError("Metadane nie zawierają wszystkich wymaganych pól formularza.")
        expected_features = [
            "brand",
            "model",
            "year",
            "mileage_km",
            "engine_capacity_cm3",
            "fuel_type",
        ]
        if metadata.get("features") != expected_features or metadata.get("currency") != "PLN":
            raise ValueError("Metadane nie spełniają kontraktu wejścia lub waluty.")
        categories = metadata["categories"]
        mapping = metadata["brand_model_mapping"]
        if (
            not isinstance(categories, dict)
            or set(categories) != {"brand", "model", "fuel_type"}
            or not isinstance(mapping, dict)
            or set(mapping) != set(categories["brand"])
            or any(
                not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(set(values)) != len(values)
                for values in categories.values()
            )
            or any(
                not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(set(values)) != len(values)
                for values in mapping.values()
            )
            or {model for models in mapping.values() for model in models}
            != set(categories["model"])
        ):
            raise ValueError("Kategorie lub relacje marka–model w metadanych są nieprawidłowe.")
        ranges = metadata["input_ranges"]
        expected_ranges = {"year", "mileage_km", "engine_capacity_cm3"}
        if not isinstance(ranges, dict) or set(ranges) != expected_ranges:
            raise ValueError("Zakresy pól liczbowych w metadanych są nieprawidłowe.")
        for bounds in ranges.values():
            if (
                not isinstance(bounds, dict)
                or set(bounds) != {"min", "max"}
                or any(type(value) is not int for value in bounds.values())
                or bounds["min"] > bounds["max"]
            ):
                raise ValueError("Zakresy pól liczbowych w metadanych są nieprawidłowe.")
        for item in model_results:
            if not isinstance(item.get("name"), str) or not item["name"]:
                raise ValueError("Lista modeli w pliku metryk jest nieprawidłowa.")
            for split in ("validation", "test"):
                result = item.get(split)
                if not isinstance(result, dict) or set(result) != {"mae", "rmse", "r2"}:
                    raise ValueError("Wyniki metryk są niekompletne.")
                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in result.values()
                ):
                    raise ValueError("Wyniki metryk zawierają nieprawidłowe liczby.")
                if result["mae"] < 0 or result["rmse"] < 0 or result["r2"] > 1:
                    raise ValueError("Wartości metryk są poza dozwolonym zakresem.")
        from src.ml.predict import _load_artifacts

        _load_artifacts(model_dir)
        return metadata, metrics
    except (
        OSError,
        ImportError,
        json.JSONDecodeError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        raise RuntimeError(f"Nieprawidłowe lub niezgodne pliki JSON: {error}") from error


def main(model_dir: Path = MODEL_DIR) -> None:
    import streamlit as st

    try:
        metadata, metrics = load_real_artifacts(model_dir)
    except FileNotFoundError:
        st.set_page_config(page_title="CarValueAI — wycena auta", page_icon="🚗")
        st.title("Szacowanie ceny samochodu")
        st.error(
            "Nie znaleziono wymaganych artefaktów modelu. "
            "Przed rozpoczęciem korzystania z aplikacji należy przygotować dane "
            "i wytrenować model."
        )
        st.code("python -m src.ml.train --data data/processed/cars_clean.csv", language="bash")
        return
    except RuntimeError as error:
        st.set_page_config(page_title="CarValueAI — wycena auta", page_icon="🚗")
        st.title("Szacowanie ceny samochodu")
        st.error(f"Nie można uruchomić aplikacji: {error}")
        st.info("Sprawdź zgodność środowiska i artefaktów z jednego treningu.")
        st.code("python -m src.ml.train --data data/processed/cars_clean.csv", language="bash")
        return

    try:
        from src.ml.predict import predict_price
    except ImportError:
        st.set_page_config(page_title="CarValueAI — wycena auta", page_icon="🚗")
        st.title("Szacowanie ceny samochodu")
        st.error("Brakuje modułu predykcji ML. Zintegruj moduł Machine Learning.")
        return

    render_app(metadata, metrics, predict_price)


if __name__ == "__main__":
    main()
