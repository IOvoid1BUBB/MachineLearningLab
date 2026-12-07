"""Input validation helpers for the Streamlit application."""

from __future__ import annotations

import math
from collections.abc import Mapping

FEATURES = (
    "brand",
    "model",
    "year",
    "mileage_km",
    "engine_capacity_cm3",
    "fuel_type",
)


def validate_car_data(car_data: Mapping[str, object], metadata: dict) -> dict:
    """Validate and normalize the six inference fields against model metadata."""
    if set(car_data) != set(FEATURES):
        raise ValueError("Formularz musi zawierać dokładnie sześć wymaganych cech auta.")

    categories = metadata["categories"]
    brand = car_data["brand"]
    model = car_data["model"]
    fuel_type = car_data["fuel_type"]
    if not isinstance(brand, str) or brand not in categories["brand"]:
        raise ValueError("Wybierz markę dostępną w danych modelu.")
    if not isinstance(model, str) or model not in metadata["brand_model_mapping"].get(brand, []):
        raise ValueError("Wybrany model nie pasuje do wskazanej marki.")
    if not isinstance(fuel_type, str) or fuel_type not in categories["fuel_type"]:
        raise ValueError("Wybierz rodzaj paliwa dostępny w danych modelu.")

    values = {}
    for field in ("year", "mileage_km", "engine_capacity_cm3"):
        value = car_data[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Rok, przebieg i pojemność muszą być liczbami całkowitymi.")
        bounds = metadata["input_ranges"][field]
        if not bounds["min"] <= value <= bounds["max"]:
            raise ValueError(f"Wartość pola „{field}” jest poza zakresem obsługiwanym przez model.")
        values[field] = value

    if fuel_type == "Electric" and values["engine_capacity_cm3"] != 0:
        raise ValueError("Dla samochodu elektrycznego pojemność silnika musi wynosić 0 cm³.")
    if fuel_type != "Electric" and values["engine_capacity_cm3"] == 0:
        raise ValueError("Dla samochodu nieelektrycznego podaj pojemność większą od 0 cm³.")

    return {
        "brand": brand,
        "model": model,
        "year": values["year"],
        "mileage_km": values["mileage_km"],
        "engine_capacity_cm3": values["engine_capacity_cm3"],
        "fuel_type": fuel_type,
    }


def validate_prediction(value: object) -> float:
    """Return a finite positive prediction, rejecting invalid model output."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Model zwrócił wynik w nieprawidłowym formacie.")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Model zwrócił nieprawidłową cenę. Sprawdź artefakty modelu.")
    return result


def compare_asking_price(estimate: float, asking_price: float) -> dict[str, float]:
    """Compare estimate to a positive asking price; percentage is relative to asking price."""
    if isinstance(asking_price, bool) or not isinstance(asking_price, (int, float)):
        raise ValueError("Cena z ogłoszenia musi być dodatnią liczbą.")
    asking_price = float(asking_price)
    if not math.isfinite(asking_price) or asking_price <= 0:
        raise ValueError("Cena z ogłoszenia musi być większa od 0 zł.")
    return {
        "difference_pln": estimate - asking_price,
        "difference_percent": (estimate - asking_price) / asking_price * 100,
    }
