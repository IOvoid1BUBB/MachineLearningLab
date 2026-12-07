"""Load and verify the Car Prices Poland raw dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

EXPECTED_RAW_SHA256 = "bc21a10a36453c0374f2a175f9afe2ec2a64b8127a3fb33e5e476b9e81032641"
EXPECTED_RAW_FILENAME = "Car_Prices_Poland_Kaggle.csv"
RAW_SOURCE_COLUMNS = (
    "mark",
    "model",
    "generation_name",
    "year",
    "mileage",
    "vol_engine",
    "fuel",
    "city",
    "province",
    "price",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / EXPECTED_RAW_FILENAME


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_checksum(
    path: Path | None = None,
    expected: str = EXPECTED_RAW_SHA256,
) -> str:
    """Verify the raw CSV checksum and return the observed digest."""
    raw_path = Path(path) if path is not None else DEFAULT_RAW_PATH
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. "
            "Download Car Prices Poland v1 from Kaggle into data/raw/."
        )
    observed = sha256_file(raw_path)
    if observed != expected:
        raise ValueError(
            f"Checksum mismatch for {raw_path.name}: expected {expected}, got {observed}."
        )
    return observed


def load_raw_cars(path: Path | None = None, *, verify_checksum: bool = True) -> pd.DataFrame:
    """Load the raw Kaggle CSV and optionally verify its SHA-256 digest."""
    raw_path = Path(path) if path is not None else DEFAULT_RAW_PATH
    if verify_checksum:
        verify_raw_checksum(raw_path)

    frame = pd.read_csv(raw_path)
    # Drop the anonymous export index if Pandas named it Unnamed: 0.
    unnamed = [column for column in frame.columns if str(column).startswith("Unnamed")]
    if unnamed:
        frame = frame.drop(columns=unnamed)

    missing = [column for column in RAW_SOURCE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Raw CSV is missing expected columns: {missing}")

    return frame.reset_index(drop=True)
