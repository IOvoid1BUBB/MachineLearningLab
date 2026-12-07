import json

import pandas as pd
import pytest

from src.ml.train import train_experiment


@pytest.fixture
def frame(fixtures_dir):
    return pd.read_csv(fixtures_dir / "sample_cars.csv")


@pytest.fixture(scope="session")
def trained_artifacts(fixtures_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("ml-experiment")
    provenance = json.loads((fixtures_dir / "sample_metadata.json").read_text(encoding="utf-8"))[
        "dataset"
    ]
    metrics = train_experiment(
        fixtures_dir / "sample_cars.csv",
        provenance,
        model_dir=root / "models",
        report_dir=root / "reports",
    )
    return root, metrics
