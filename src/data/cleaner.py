"""Clean and normalize Car Prices Poland listings into the shared CSV schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import REPO_ROOT, load_raw_cars, sha256_file

CLEAN_COLUMNS = (
    "brand",
    "model",
    "year",
    "mileage_km",
    "engine_capacity_cm3",
    "fuel_type",
    "price_pln",
)

COLUMN_MAP = {
    "mark": "brand",
    "model": "model",
    "year": "year",
    "mileage": "mileage_km",
    "vol_engine": "engine_capacity_cm3",
    "fuel": "fuel_type",
    "price": "price_pln",
}

# Dataset coverage documented by the publisher: listings collected in January 2022.
DATASET_YEAR_MIN = 1945
DATASET_YEAR_MAX = 2022

FUEL_ALIASES: Mapping[str, str] = {
    "gasoline": "Gasoline",
    "petrol": "Gasoline",
    "benzyna": "Gasoline",
    "diesel": "Diesel",
    "oil": "Diesel",
    "lpg": "LPG",
    "cng": "CNG",
    "hybrid": "Hybrid",
    "electric": "Electric",
    "ev": "Electric",
    "elektryczny": "Electric",
    "elektryczne": "Electric",
}

DEFAULT_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "cars_clean.csv"


@dataclass
class CleaningReport:
    """Row-level audit produced by the cleaning pipeline."""

    rows_raw: int
    rows_clean: int
    dropped_missing_required: int = 0
    dropped_invalid_price: int = 0
    dropped_invalid_year: int = 0
    dropped_invalid_mileage: int = 0
    dropped_invalid_engine: int = 0
    dropped_invalid_fuel: int = 0
    dropped_duplicates: int = 0
    electric_zero_engine_kept: int = 0
    missingness: dict[str, dict[str, float | int]] = field(default_factory=dict)
    raw_missingness: dict[str, dict[str, float | int]] = field(default_factory=dict)
    zero_engine_total: int = 0
    zero_engine_electric: int = 0
    zero_engine_combustion: int = 0
    fuel_vocabulary: list[str] = field(default_factory=list)
    brand_count: int = 0
    model_count: int = 0
    year_min: int | None = None
    year_max: int | None = None
    price_min: float | None = None
    price_max: float | None = None
    output_path: str | None = None
    output_sha256: str | None = None

    @property
    def rows_dropped(self) -> int:
        return self.rows_raw - self.rows_clean

    def to_dict(self) -> dict[str, object]:
        return {
            "rows_raw": self.rows_raw,
            "rows_clean": self.rows_clean,
            "rows_dropped": self.rows_dropped,
            "dropped_missing_required": self.dropped_missing_required,
            "dropped_invalid_price": self.dropped_invalid_price,
            "dropped_invalid_year": self.dropped_invalid_year,
            "dropped_invalid_mileage": self.dropped_invalid_mileage,
            "dropped_invalid_engine": self.dropped_invalid_engine,
            "dropped_invalid_fuel": self.dropped_invalid_fuel,
            "dropped_duplicates": self.dropped_duplicates,
            "electric_zero_engine_kept": self.electric_zero_engine_kept,
            "missingness": dict(self.missingness),
            "raw_missingness": dict(self.raw_missingness),
            "zero_engine_total": self.zero_engine_total,
            "zero_engine_electric": self.zero_engine_electric,
            "zero_engine_combustion": self.zero_engine_combustion,
            "fuel_vocabulary": list(self.fuel_vocabulary),
            "brand_count": self.brand_count,
            "model_count": self.model_count,
            "year_min": self.year_min,
            "year_max": self.year_max,
            "price_min": self.price_min,
            "price_max": self.price_max,
            "output_path": self.output_path,
            "output_sha256": self.output_sha256,
        }


def audit_missingness(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """
    Count null values per cleaned-schema column after mapping/coercion.

    Learned predictor imputation stays in the ML module; this audit documents
    source gaps before rows are dropped to satisfy the non-null CSV contract.
    """
    rows = len(frame)
    audit: dict[str, dict[str, float | int]] = {}
    for column in CLEAN_COLUMNS:
        series = frame[column]
        missing = int(series.isna().sum())
        rate = round((missing / rows) if rows else 0.0, 6)
        audit[column] = {"missing": missing, "rate": rate}
    return audit


def audit_raw_missingness(raw: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Count null values in the raw source columns before mapping."""
    rows = len(raw)
    audit: dict[str, dict[str, float | int]] = {}
    for column in raw.columns:
        missing = int(raw[column].isna().sum())
        rate = round((missing / rows) if rows else 0.0, 6)
        audit[str(column)] = {"missing": missing, "rate": rate}
    return audit


def _normalize_text(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = " ".join(str(value).split()).strip()
    return text or None


def normalize_fuel_type(value: object) -> str | None:
    """Map a raw fuel label to a deterministic English category."""
    text = _normalize_text(value)
    if text is None:
        return None
    mapped = FUEL_ALIASES.get(text.casefold())
    if mapped is not None:
        return mapped
    # Keep unknown nonempty labels in Title Case rather than inventing a category.
    return text.title()


def _to_nullable_int(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    # Reject non-integer numeric values (e.g. 1.5) before casting.
    fractional = numeric.notna() & ((numeric % 1) != 0)
    numeric = numeric.mask(fractional)
    return numeric


def map_raw_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Select and rename source columns into the shared schema names."""
    missing = [source for source in COLUMN_MAP if source not in raw.columns]
    if missing:
        raise ValueError(f"Cannot map raw columns; missing: {missing}")

    frame = raw.loc[:, list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()
    frame["brand"] = frame["brand"].map(_normalize_text)
    frame["model"] = frame["model"].map(_normalize_text)
    frame["fuel_type"] = frame["fuel_type"].map(normalize_fuel_type)
    frame["year"] = _to_nullable_int(frame["year"])
    frame["mileage_km"] = _to_nullable_int(frame["mileage_km"])
    frame["engine_capacity_cm3"] = _to_nullable_int(frame["engine_capacity_cm3"])
    frame["price_pln"] = pd.to_numeric(frame["price_pln"], errors="coerce")
    return frame


def clean_cars(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Clean raw listings into the shared non-null CSV contract.

    Learned predictor imputation remains an ML-training concern. Rows that cannot
    satisfy the required cleaned schema are dropped and counted in the audit.
    Valid Electric vehicles with zero displacement are retained.
    """
    mapped = map_raw_columns(raw)
    report = CleaningReport(rows_raw=len(mapped), rows_clean=0)
    report.raw_missingness = audit_raw_missingness(raw)
    report.missingness = audit_missingness(mapped)
    frame = mapped.copy()

    required_text = ["brand", "model", "fuel_type"]
    missing_mask = frame[required_text].isna().any(axis=1)
    report.dropped_missing_required += int(missing_mask.sum())
    frame = frame.loc[~missing_mask].copy()

    price = frame["price_pln"]
    invalid_price = price.isna() | ~np.isfinite(price) | (price <= 0)
    report.dropped_invalid_price += int(invalid_price.sum())
    frame = frame.loc[~invalid_price].copy()

    year = frame["year"]
    invalid_year = year.isna() | (year < DATASET_YEAR_MIN) | (year > DATASET_YEAR_MAX)
    report.dropped_invalid_year += int(invalid_year.sum())
    frame = frame.loc[~invalid_year].copy()

    mileage = frame["mileage_km"]
    invalid_mileage = mileage.isna() | (mileage < 0)
    report.dropped_invalid_mileage += int(invalid_mileage.sum())
    frame = frame.loc[~invalid_mileage].copy()

    # Electric with missing capacity becomes an explicit zero; combustion gaps drop.
    electric_mask = frame["fuel_type"] == "Electric"
    capacity = frame["engine_capacity_cm3"]
    report.zero_engine_total = int((capacity == 0).sum())
    report.zero_engine_electric = int((electric_mask & (capacity == 0)).sum())
    report.zero_engine_combustion = int((~electric_mask & (capacity == 0)).sum())

    fill_electric = electric_mask & capacity.isna()
    frame.loc[fill_electric, "engine_capacity_cm3"] = 0
    capacity = frame["engine_capacity_cm3"]

    zero_electric = electric_mask & (capacity == 0)
    report.electric_zero_engine_kept = int(zero_electric.sum())

    invalid_engine = capacity.isna() | (capacity < 0) | ((capacity == 0) & ~electric_mask)
    report.dropped_invalid_engine += int(invalid_engine.sum())
    frame = frame.loc[~invalid_engine].copy()

    invalid_fuel = frame["fuel_type"].isna()
    report.dropped_invalid_fuel += int(invalid_fuel.sum())
    frame = frame.loc[~invalid_fuel].copy()

    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset=list(CLEAN_COLUMNS), keep="first")
    report.dropped_duplicates = before_dedup - len(frame)

    frame = frame.loc[:, list(CLEAN_COLUMNS)].copy()
    frame["brand"] = frame["brand"].astype("string")
    frame["model"] = frame["model"].astype("string")
    frame["fuel_type"] = frame["fuel_type"].astype("string")
    frame["year"] = frame["year"].astype("int64")
    frame["mileage_km"] = frame["mileage_km"].astype("int64")
    frame["engine_capacity_cm3"] = frame["engine_capacity_cm3"].astype("int64")
    frame["price_pln"] = frame["price_pln"].astype("float64")
    frame = frame.sort_values(
        by=["brand", "model", "year", "mileage_km", "price_pln"],
        kind="mergesort",
    ).reset_index(drop=True)

    report.rows_clean = len(frame)
    report.fuel_vocabulary = sorted(frame["fuel_type"].unique().tolist())
    report.brand_count = int(frame["brand"].nunique())
    report.model_count = int(frame["model"].nunique())
    if len(frame):
        report.year_min = int(frame["year"].min())
        report.year_max = int(frame["year"].max())
        report.price_min = float(frame["price_pln"].min())
        report.price_max = float(frame["price_pln"].max())

    return frame, report


def export_clean_cars(
    frame: pd.DataFrame,
    path: Path | None = None,
    report: CleaningReport | None = None,
) -> Path:
    """Write the cleaned CSV with the shared UTF-8 / comma / no-index contract."""
    output = Path(path) if path is not None else DEFAULT_PROCESSED_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.loc[:, list(CLEAN_COLUMNS)]
    ordered.to_csv(output, index=False, encoding="utf-8", lineterminator="\n")
    if report is not None:
        report.output_path = str(output)
        report.output_sha256 = sha256_file(output)
    return output


def prepare_clean_dataset(
    raw_path: Path | None = None,
    output_path: Path | None = None,
    *,
    verify_checksum: bool = True,
) -> tuple[pd.DataFrame, CleaningReport, Path]:
    """Load, clean and export the processed cars CSV."""
    raw = load_raw_cars(raw_path, verify_checksum=verify_checksum)
    clean, report = clean_cars(raw)
    path = export_clean_cars(clean, output_path, report=report)
    return clean, report, path
