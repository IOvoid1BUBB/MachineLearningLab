import csv
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def fixtures_dir():
    return Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cars(fixtures_dir):
    with (fixtures_dir / "sample_cars.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="session")
def metadata(fixtures_dir):
    return json.loads((fixtures_dir / "sample_metadata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def metrics(fixtures_dir):
    return json.loads((fixtures_dir / "sample_metrics.json").read_text(encoding="utf-8"))
