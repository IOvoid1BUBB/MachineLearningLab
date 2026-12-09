# CarValueAI

## Project Overview

CarValueAI is a local academic regression prototype that estimates historical
used-car **listing prices in PLN** from six attributes. The Polish Streamlit
interface presents predictions, an optional asking-price comparison and held-out
metrics. The course demonstration is on 10 December 2026.

## Features

- Deterministic cleaning, schema validation and six EDA charts.
- Five regression pipelines with training-only preprocessing and group-safe CV.
- Complete saved pipeline with dataset hash, provenance and run identities.
- Metadata-driven brand/model selectors, numeric ranges and input validation.
- Actual predictions, asking-price comparison and held-out model results.
- Unit and integration tests using synthetic fixtures in temporary directories.

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Seaborn and Streamlit;
Pytest and Ruff for verification. Direct dependencies are pinned in
`requirements.txt`; transitive dependencies are not locked.

## Architecture

Data Engineering exports `data/processed/cars_clean.csv`. ML trains separately
and writes a complete pipeline, metrics and metadata under `models/`.
Streamlit reads the JSON files and calls
`src.ml.predict.predict_price(car_data: dict) -> float` in process.
See [architecture](docs/architecture.md) and [shared contract](docs/data-contract.md).

## Dataset

[Car Prices Poland](https://www.kaggle.com/datasets/aleksandrglotov/car-prices-poland),
version 1, by Aleksandr Glotov. The existing [source audit](docs/data.md) records
the publisher-declared **CC0: Public Domain** license and January 2022 collection
window. Individual listing dates are unavailable. The publisher metadata could
not be independently retrieved during this integration session; the raw CSV is
not present locally.

The available cleaned file has **109,696 rows**, 23 brands, 328 models and six fuel
categories. Features: `brand`, `model`, `year`, `mileage_km`,
`engine_capacity_cm3`, `fuel_type`; `price_pln` is exclusively the target.
The existing raw audit records 117,927 rows, 375 invalid engine entries removed
and 7,856 exact duplicates removed. The cleaned contract was rechecked locally.

CSV datasets are tracked under the current `AGENTS.md` policy. Generated models
and training artifacts stay local and ignored. Older notes describing CSVs as
ignored are superseded by this policy.

To reproduce preparation, follow [the source instructions](docs/data.md).
A convenience mirror is available with the same mandatory raw checksum;
its license metadata is not the license authority:

```bash
mkdir -p data/raw
curl -fL 'https://huggingface.co/datasets/jason1966/aleksandrglotov_car-prices-poland/resolve/main/Car_Prices_Poland_Kaggle.csv' -o data/raw/Car_Prices_Poland_Kaggle.csv
python -m src.data verify-raw
python -m src.data prepare
python -m src.data eda
```

Raw SHA-256:
`bc21a10a36453c0374f2a175f9afe2ec2a64b8127a3fb33e5e476b9e81032641`.
Prepared CSV SHA-256 with LF endings:
`fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e`.
Do not bypass raw checksum verification for real experiments.

## Machine Learning Models

All five candidates are implemented and have real results:
Dummy Regressor (median), Linear Regression, Decision Tree, Random Forest and
Gradient Boosting. `Pipeline` and `ColumnTransformer` fit imputation and one-hot
encoding within folds; linear regression also scales numeric inputs.

## Model Evaluation

Seed 42; 87,601 training rows and 22,095 held-out rows. Identical six-feature
tuples stay together across the holdout and three training CV folds.
The smallest **mean CV MAE** selects Random Forest before test evaluation.
The saved pipeline remains fitted on the training partition.

The final real-data training run on 9 December 2026 reproduced the previous
results exactly: `20261209T115358628861Z-fdbf3d3565e0`. The saved pipeline was checked
against the holdout again. Test results are separate from CV:

| Model | CV MAE (PLN) | Test MAE (PLN) | Test MSE (PLN²) | Test RMSE (PLN) | Test R² |
|---|---:|---:|---:|---:|---:|
| Dummy median | 45,244.53 | 47,433.05 | 7,715,244,669.95 | 87,836.47 | -0.1276 |
| Linear regression | 22,349.06 | 22,547.68 | 1,472,607,006.68 | 38,374.56 | 0.7848 |
| Decision tree | 11,538.44 | 11,457.06 | 570,158,776.67 | 23,878.00 | 0.9167 |
| Random forest | **10,124.67** | **9,823.32** | **409,741,746.13** | **20,242.08** | **0.9401** |
| Gradient boosting | 14,298.32 | 14,541.14 | 695,389,118.87 | 26,370.23 | 0.8984 |

All four metrics for CV and test are in local `reports/ml/experiment.json`.
`models/metrics.json` contains CV/test MAE, RMSE and R² for the UI's schema 1.
See [ML methodology and configuration](docs/machine-learning.md).

## Installation

Use Python 3.11 (CI reference) or a supported newer version. In Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.
For an existing demo environment, activate it without recreating it.
Load only trusted Joblib files. Training/loading require matching scientific
library versions and Python major/minor versions. Retrain after changing
environments; copying an incompatible model will fail.

## Training

With the checked-in cleaned CSV, training requires no raw download:

```bash
python -m src.ml.train --data data/processed/cars_clean.csv
```

This reads verified `reports/ml/dataset_provenance.json` (or a CSV sidecar if
present), verifies the exact CSV hash, compares all five fixed pipelines and
exports:

- `models/model.joblib`, `models/metrics.json`, `models/metadata.json`.
- `reports/ml/experiment.json`, `model_comparison.png`, `residuals.png`.

Training overwrites generated artifacts; stop inference during retraining.
It can take substantially longer than fixture tests. No tuning or test-driven
reselection is performed. If the hash fails on a Windows checkout, check line
endings: LF-to-CRLF conversion changes bytes without changing records.
Do not alter provenance to conceal a different dataset.

For the current CRLF checkout, integration used a temporary LF copy. This
preserves records and verifies the original audited hash without changing the
versioned CSV:

```bash
task_csv_dir=$(mktemp -d)
sed 's/\r$//' data/processed/cars_clean.csv > "$task_csv_dir/cars_clean.csv"
python -m src.ml.train --data "$task_csv_dir/cars_clean.csv"
```

A repository LF policy for CSV files is the proposed permanent fix; it has not
been applied in this task.

## Running the Application

From the repository root with compatible artifacts:

```bash
python -m streamlit run app.py
```

Open the displayed URL, select the six attributes and click **Oszacuj cenę**.
An optional positive asking price enables comparison:
`(estimate - asking) / asking × 100%`. The UI shows the estimate above/below
the asking price, without a purchase recommendation.

**Outstanding integration issue:** when artifacts are missing, the current
`app.py` still opens a labeled synthetic development demo with a fixed 50,000 PLN
value. Finalization requires replacing that fallback with an actionable training
message. This fallback remains an outstanding finalization item. Always run the real
artifact preflight in the demo script before presenting.

## Testing and Code Quality

```bash
python -m pytest -v
python -m ruff check .
python -m ruff format --check .
git diff --check
```

Standard tests need no network, real dataset or production model. Integration
tests join cleaning/export, training, serialization, public prediction and
Streamlit using temporary synthetic bundles. The production entry rejects
synthetic metadata. A separate real smoke test submitted three observed vehicles
through the actual pipeline and Streamlit AppTest and checked comparisons.

CI installs dependencies and runs Ruff/Pytest on Python 3.11; its actual remote
run was not verified. Local integration used an existing Python 3.14 environment
with installed versions differing from requirement pins. A new isolated
environment was created, but installation failed because network sockets were
blocked (WinError 10013); the raw download also failed. Installation with pinned
dependencies and raw-to-clean reproducibility remain unverified. Local success
does not establish success in that clean environment.

## Project Structure

| Path | Content |
|---|---|
| `app.py`, `src/ui/` | Polish UI, validation and comparison |
| `src/data/`, `data/` | Source verification, cleaning, EDA and CSV data |
| `src/ml/`, `models/` | Training, evaluation, prediction and local artifacts |
| `reports/eda/`, `reports/ml/` | EDA and experiment outputs |
| `notebooks/` | Reproducible entry points, currently without saved outputs |
| `tests/` | Data, ML, UI and integration tests; synthetic fixtures |
| `presentation/` | Polish talk outline and real demo scenarios |

## Documentation

- [Data source and cleaning](docs/data.md).
- [ML methodology, artifacts and prediction API](docs/machine-learning.md).
- [Application module notes](docs/application.md).
- [Architecture](docs/architecture.md) and [shared contract](docs/data-contract.md).
- [EDA summary](reports/eda/eda_summary.md) and [EDA notebook](notebooks/01_exploratory_analysis.ipynb).
- [Model comparison notebook](notebooks/02_model_comparison.ipynb).
- [Presentation outline](presentation/outline.md) and [demo script](presentation/demo-script.md).

## Team Responsibilities

Data Engineering & EDA verifies the source and exports cleaned data and analysis.
Machine Learning & Model Evaluation owns preprocessing, experiments and inference.
Application & UI owns the Polish form, validation and result presentation.
Integration verifies boundaries and prepares shared documentation/demo materials.

## Limitations

- January 2022 asking prices do not establish current market or transaction values.
- Six features omit condition, accident history, equipment and other factors.
- Individual errors can be large; test MAE is an average, not a per-car guarantee.
- The API rejects unknown categories, invalid brand/model pairs and numbers outside
  training ranges. Encoder support for unseen categories during evaluation does
  not make them supported UI inputs.
- Feature grouping cannot identify every repeated listing without vehicle IDs.
- Existing EDA uses the full cleaned dataset; it is descriptive, not independent
  validation evidence. Fixed parameters and CV selection use training data.
- Demo examples are training observations and demonstrate operation, not accuracy.
- Raw-data reproduction, clean installation and a timed team rehearsal are pending.
