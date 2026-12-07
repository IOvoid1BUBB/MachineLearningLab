import math
from datetime import date


def test_csv_schema_and_valid_values(cars, metadata):
    columns = [
        "brand",
        "model",
        "year",
        "mileage_km",
        "engine_capacity_cm3",
        "fuel_type",
        "price_pln",
    ]
    assert len(cars) >= 6
    last_year = date.fromisoformat(metadata["dataset"]["collected_to"]).year
    for row in cars:
        assert list(row) == columns
        assert all(isinstance(value, str) and value.strip() for value in row.values())
        assert 0 < int(row["year"]) <= last_year
        assert int(row["mileage_km"]) >= 0
        capacity = int(row["engine_capacity_cm3"])
        assert capacity >= 0
        assert capacity > 0 or row["fuel_type"] == "Electric"
        price = float(row["price_pln"])
        assert math.isfinite(price) and price > 0
    assert len({tuple(row.values()) for row in cars}) == len(cars)


def test_csv_covers_diverse_examples(cars):
    for key in ("brand", "model", "year", "mileage_km", "fuel_type", "price_pln"):
        assert len({row[key] for row in cars}) >= 3
