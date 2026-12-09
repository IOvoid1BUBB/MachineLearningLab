from pathlib import Path

import pandas as pd

from src.data.cleaner import (
    CLEAN_COLUMNS,
    audit_missingness,
    audit_raw_missingness,
    clean_cars,
    export_clean_cars,
    map_raw_columns,
    normalize_fuel_type,
)
from src.data.loader import load_raw_cars, sha256_file

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DIRTY_RAW = FIXTURES / "raw_cars_dirty.csv"


def test_normalize_fuel_aliases():
    assert normalize_fuel_type("petrol") == "Gasoline"
    assert normalize_fuel_type("DIESEL") == "Diesel"
    assert normalize_fuel_type(" electric ") == "Electric"
    assert normalize_fuel_type("CNG") == "CNG"


def test_audit_missingness_counts_null_predictors_and_target():
    raw = load_raw_cars(DIRTY_RAW, verify_checksum=False)
    mapped = map_raw_columns(raw)
    audit = audit_missingness(mapped)
    raw_audit = audit_raw_missingness(raw)

    assert set(audit) == set(CLEAN_COLUMNS)
    assert audit["brand"]["missing"] >= 1
    assert audit["engine_capacity_cm3"]["missing"] >= 1
    assert audit["price_pln"]["missing"] >= 1
    assert 0.0 <= audit["brand"]["rate"] <= 1.0
    assert "vol_engine" in raw_audit
    assert raw_audit["vol_engine"]["missing"] >= 1


def test_clean_cars_maps_schema_and_drops_invalid_rows(tmp_path):
    raw = load_raw_cars(DIRTY_RAW, verify_checksum=False)
    clean, report = clean_cars(raw)

    assert list(clean.columns) == list(CLEAN_COLUMNS)
    assert report.rows_raw == len(raw)
    assert report.rows_clean == len(clean)
    assert report.missingness["engine_capacity_cm3"]["missing"] >= 1
    assert report.raw_missingness["vol_engine"]["missing"] >= 1
    assert report.zero_engine_combustion >= 1
    assert report.dropped_duplicates >= 1
    assert report.dropped_invalid_price >= 1
    assert report.dropped_invalid_year >= 1
    assert report.dropped_invalid_mileage >= 1
    assert report.dropped_invalid_engine >= 1
    assert report.dropped_missing_required >= 1

    # Exact duplicate BMW rows collapse to one.
    bmw = clean[(clean["brand"] == "BMW") & (clean["model"] == "3 Series")]
    assert len(bmw) == 1

    # Valid Electric zeros and missing-capacity Electric filled to zero are kept.
    electric = clean[clean["fuel_type"] == "Electric"]
    assert len(electric) >= 2
    assert set(electric["engine_capacity_cm3"].tolist()) == {0}
    assert report.electric_zero_engine_kept >= 1
    assert {"Leaf", "Ioniq"} <= set(electric["model"])

    # Combustion with zero displacement is removed.
    assert not ((clean["fuel_type"] != "Electric") & (clean["engine_capacity_cm3"] == 0)).any()

    # Petrol alias becomes Gasoline.
    assert "Gasoline" in set(clean["fuel_type"])
    assert clean["price_pln"].gt(0).all()
    assert clean.notna().all().all()

    output = export_clean_cars(clean, tmp_path / "cars_clean.csv", report=report)
    reloaded = pd.read_csv(output)
    assert list(reloaded.columns) == list(CLEAN_COLUMNS)
    assert report.output_sha256 == sha256_file(output)
    assert len(reloaded) == len(clean)


def test_clean_export_is_utf8_comma_no_index(tmp_path):
    raw = load_raw_cars(DIRTY_RAW, verify_checksum=False)
    clean, _ = clean_cars(raw)
    output = export_clean_cars(clean, tmp_path / "cars_clean.csv")
    text = output.read_text(encoding="utf-8")
    header, first_row, *_rest = text.strip().splitlines()
    assert header == ",".join(CLEAN_COLUMNS)
    assert first_row.count(",") == len(CLEAN_COLUMNS) - 1
    assert not header.startswith("Unnamed")
    assert not first_row.split(",", 1)[0].isdigit()


def test_clean_export_has_deterministic_lf_bytes(tmp_path):
    raw = load_raw_cars(DIRTY_RAW, verify_checksum=False)
    clean, _ = clean_cars(raw)
    first = export_clean_cars(clean, tmp_path / "first.csv")
    second = export_clean_cars(clean, tmp_path / "second.csv")
    content = first.read_bytes()
    assert b"\r" not in content
    assert content.endswith(b"\n")
    assert content.decode("utf-8").splitlines()[0] == ",".join(CLEAN_COLUMNS)
    assert content == second.read_bytes()
    assert sha256_file(first) == sha256_file(second)
