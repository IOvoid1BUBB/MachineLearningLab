# Architecture

CarValueAI is a local Python application with three modules exchanging files and
one in-process prediction function. It has no separate backend, database or API.

| Module | Responsibility | Output |
|---|---|---|
| Data Engineering & EDA | Audit source, clean deterministically, export data and analysis | CSV and EDA report |
| Machine Learning | Split data, fit preprocessing/regression, evaluate and persist | Joblib pipeline and JSON artifacts |
| Application & UI | Polish form, validation, prediction and metric presentation | Local Streamlit interface |

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Engineering]
    B --> C[Processed Dataset]
    C --> D[Machine Learning]
    D --> E[Model and Metadata]
    E --> F[Streamlit Application]
```

The diagram flows vertically for readability. Training runs separately from the
application. The UI calls `src/ml/predict.py:predict_price` in the same process;
the pipeline performs the same preprocessing at training and inference time.

## Directory layout

```text
MachineLearningLab/
├── .github/workflows/ci.yml
├── assets/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── architecture.md
│   └── data-contract.md
├── models/
├── reports/
│   ├── eda/
│   └── ml/
├── src/
│   ├── __init__.py
│   ├── data/__init__.py
│   ├── ml/__init__.py
│   └── ui/__init__.py
├── tests/
│   ├── data/
│   ├── ml/
│   ├── ui/
│   └── fixtures/
├── .gitignore
├── AGENTS.md
├── IMPLEMENTATION_PLAN.md
├── README.md
├── requirements.txt
└── pyproject.toml
```

The existing repository root is retained; no nested `CarValueAI/` copy is created.
Empty output directories use `.gitkeep`. Source packages contain only package
markers at this stage; `app.py` and prediction logic belong to later tasks.

## Integration and independent development

The shared [data contract](data-contract.md) specifies CSV, JSON and Joblib paths
and schemas. Data exports `data/processed/cars_clean.csv`. ML consumes that CSV,
then exports the pipeline, metrics and metadata under `models/`. UI reads JSON
for fields, ranges, provenance and metric labels, and calls the prediction API.
All three artifacts must have compatible versions before inference is enabled.

Data work can use the synthetic CSV as an expected output example. ML can use it
to develop preprocessing and integration tests without publishing synthetic
metrics as experiment results. UI can read the sample JSON and inject a test-local
mock with the documented prediction signature, returning a clearly synthetic
value. Mocks are not implemented as production modules and must be removed from
the final demonstration path. Missing real artifacts must produce a clear error.

Fit preprocessing only on the training partition or training folds. Choose models
using training-only validation before evaluating the held-out test partition.
Persist the complete pipeline so the UI does not recreate preprocessing.

## Interpretation limits

The target is a historical listing price in PLN. It does not represent a completed
transaction or the current market. Show the dataset's collection period and
limitations beside predictions. Verify actual provenance during the data task;
synthetic fixture dates and prices are not evidence about the real source.
