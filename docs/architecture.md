# Architecture

CarValueAI is a local Python application with three modules exchanging files and
one in-process prediction function. Training runs separately from Streamlit.

| Module | Entry points | Outputs / consumers |
|---|---|---|
| Data Engineering & EDA | `python -m src.data verify-raw/prepare/eda` | Clean CSV for ML; EDA figures and summary |
| Machine Learning | `python -m src.ml.train`; `src.ml.predict.predict_price` | Complete pipeline, JSON artifacts and ML reports; inference for UI |
| Application & UI | `python -m streamlit run app.py` | Polish form, PLN prediction, comparison and held-out metrics |

```mermaid
flowchart TD
    R["Raw CSV"] --> D["Data cleaning"]
    D --> C["Clean CSV"]
    C --> T["Training and CV"]
    T --> P["Saved pipeline"]
    T --> J["Metrics and metadata"]
    P --> I["Prediction function"]
    J --> I
    J --> U["Streamlit UI"]
    U --> I
    I --> U
```

## Files and boundaries

- `src/data/loader.py` verifies raw SHA-256 and loads source columns.
  `cleaner.py` maps, validates, deduplicates and exports
  `data/processed/cars_clean.csv`; `analysis.py` produces `reports/eda/`.
- `src/ml/preprocessing.py` validates the cleaned schema, constructs preprocessing
  and group-safe holdout/CV partitions. `train.py` compares five fixed pipelines
  and selects by training CV MAE. `evaluate.py` computes metrics and plots.
- `models/model.joblib` holds the fitted winning pipeline and preprocessing.
  `metrics.json` separates validation/test results; `metadata.json` supplies
  training-only categories, mappings, ranges, provenance, library versions and
  schema/model identities.
- `reports/ml/experiment.json` records all four metrics, parameters and row indices.
  `model_comparison.png` and `residuals.png` visualize the real experiment.
  `dataset_provenance.json` is versioned input; generated ML reports are ignored.
- `app.py` validates real metadata, metrics and the complete compatible pipeline
  before rendering; missing or invalid artifacts stop startup with a Polish message. `src/ui/components.py` builds
  selectors from metadata and calls the prediction API after validation in
  `src/ui/validation.py`. Asking price is used only for display comparison.

The [shared contract](data-contract.md) is authoritative where the original plan
differs. CSV datasets are tracked under the current agent instructions. Binary
models and generated training artifacts are local and excluded from Git.

## Training and inference

Identical six-feature tuples stay in the same partition even if targets differ.
Seed 42 controls the approximately 80/20 group split and shuffled three-fold
training validation. Every fold fits its own preprocessing. Selection uses mean
validation MAE before touching the test set. The saved model remains fitted on
the training partition.

```python
from src.ml.predict import predict_price

price = predict_price(car_data)  # exactly six input features; Python float, PLN
```

Inference loads the current bundle per call, validates its identities and library
versions, checks input types/ranges and known brand/model membership, then calls
the complete pipeline. There is no model load at module import time.
Invalid inputs raise `ValueError`, missing artifacts `FileNotFoundError`, and
corrupt/incompatible bundles or invalid model output `RuntimeError`.

Metadata, metrics and pipeline must share schema 1 and one `model_version`.
Load only trusted Joblib files. Export is not transactional: stop the UI during
training and do not mix files from different runs. Retrain after environment
changes.

## Verification and interpretation

Unit tests cover each module. `tests/integration/test_smoke.py` joins cleaning,
serialized inference and the Streamlit form using temporary synthetic data.
It also verifies that the production entry rejects a synthetic trained bundle.
Real validation is separate: dataset hash, split isolation, training-only
metadata, held-out pipeline metrics and three actual-model UI submissions were
checked on 9 December 2026.

Existing EDA describes the full cleaned dataset; it is not an independent test
evaluation. No test-driven tuning was added during integration. The target is a
January 2022 listing price, not a transaction price or current market value.
See [README](../README.md) for reproduction limitations and
[ML documentation](machine-learning.md) for methodology.
