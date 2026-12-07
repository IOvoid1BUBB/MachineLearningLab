# Machine learning module

CarValueAI estimates **historical listing prices in PLN**. It does not estimate
current market value or transaction prices. Training is a separate CPU process;
the Streamlit application calls `src.ml.predict.predict_price` for inference.

## Implementation and current integration status

The module implements five complete regression pipelines, group-safe splitting,
training-only cross-validation, evaluation, plots, persistence and lazy inference.
On 7 December 2026, `data/processed/cars_clean.csv` was absent from this checkout.
No real experiment, model selection result or production artifact is claimed.
Fixture experiments belong exclusively to tests and temporary directories.

The remaining integration dependency is the cleaned CSV plus verified provenance
from Data Engineering. The contract requires collection coverage, license and
download information; these cannot be inferred reliably from the seven CSV
columns. The training command requires a provenance JSON sidecar, rather than
inventing these fields or copying fixture provenance.

## Input and preprocessing

The authoritative schema is [the shared contract](data-contract.md). The CSV must
have these columns, in order, without an exported index:

| Column | Role | Requirements |
|---|---|---|
| `brand` | Categorical feature | Nonempty string |
| `model` | Categorical feature | Nonempty string |
| `year` | Numeric feature | Positive integer, within collection coverage |
| `mileage_km` | Numeric feature | Nonnegative integer |
| `engine_capacity_cm3` | Numeric feature | Nonnegative integer; zero only for Electric |
| `fuel_type` | Categorical feature | Nonempty normalized string |
| `price_pln` | Target only | Finite positive number |

Encoding is UTF-8, separator comma, decimal separator dot. Validation rejects
invalid cleaned data, including nulls. It does not clean raw data. Independently,
the reusable preprocessor supports missing values: median imputation for numeric
features, constant `__missing__` imputation for categorical features and
`OneHotEncoder(handle_unknown="ignore", sparse_output=True)`. Linear regression
also uses `StandardScaler` on numeric features. The `ColumnTransformer` retains
sparse output when possible, and all estimators accept sparse input, including
Gradient Boosting; no explicit conversion of the full matrix to dense is used.
Preprocessing lives inside each model's `Pipeline` and is fitted separately in
every training fold. Neither target values nor held-out rows enter preprocessing.

## Split, validation and selection

Seed 42 controls every randomized estimator and partition. Identical six-feature
tuples define conservative vehicle groups, regardless of differing targets.
`GroupShuffleSplit` holds out approximately 20% of groups. A shuffled `KFold`
over training group IDs creates three shared validation folds. With unique rows,
this is an ordinary shuffled three-fold partition. Repeated groups never cross
holdout or fold boundaries. Unequal group sizes can change the row proportion;
the report records actual counts and all row indices (zero-based CSV data rows).
At least eight distinct feature groups are required, so validation folds and the
holdout each have enough observations for R².

All five candidates use identical partitions, features and metrics:

| Candidate | Fixed estimator configuration |
|---|---|
| `dummy` | Median strategy, appropriate for MAE |
| `linear_regression` | Default linear regression; scaled numeric inputs |
| `decision_tree` | Maximum depth 16, minimum leaf size 5 |
| `random_forest` | 100 trees, depth 18, minimum leaf size 3, one worker |
| `gradient_boosting` | 100 stages, depth 3, minimum leaf size 5 |

Minimum arithmetic mean **validation MAE** selects the winner. Exact ties follow
the table's candidate order. Configurations and selection are frozen before
fitting every candidate on all training rows and evaluating the common holdout.
Test scores never change the selected model. The saved pipeline remains fitted
on the training partition; there is no subsequent full-dataset refit or tuning.

MAE and RMSE are in PLN, MSE in PLN², and R² is unitless and may be negative.
Each JSON model entry has separate `validation` and `test` results. `mse` is an
additive field alongside the three contract metrics. Undefined or nonfinite
results prevent export; JSON serialization explicitly disallows NaN/Infinity.

## Training and provenance

Run from the repository root in Bash using the project Python environment:

```bash
python -m src.ml.train --data data/processed/cars_clean.csv
```

This reads `data/processed/cars_clean.provenance.json` by default. To use an
existing verified provenance document at another location:

```bash
python -m src.ml.train --data data/processed/cars_clean.csv --provenance path/to/verified_provenance.json
```

The provenance document is a JSON object with the `dataset` fields from the
contract: nonempty strings `name`, `source`, `version`, `collected_from`,
`collected_to`, `limitations`, `license`, `downloaded_at`, and `synthetic: false`.
Collection dates must be ISO `YYYY-MM-DD`; `downloaded_at` is an ISO date or
datetime. Supply verified values, not placeholders. The module calculates the
processed CSV's SHA-256 and row count from the exact bytes used in the experiment.
If the provenance also supplies `sha256` or `row_count`, they must match.
The sidecar is an ML input convention, not a change to the shared contract or
an automatically generated file in the data module.

The programmatic `train_experiment(data_path, provenance, model_dir=...,
report_dir=...)` is also available to tests and the notebook. Synthetic provenance
cannot export into either default production output directory. Never label
synthetic data as real to bypass this check.

## Persistence and reports

After a successful experiment, training creates:

| Local output | Content |
|---|---|
| `models/model.joblib` | Complete fitted winning pipeline and version identities |
| `models/metrics.json` | Five models, CV/test MAE/MSE/RMSE/R² and protocol |
| `models/metadata.json` | Training-only categories, mappings, ranges, provenance and versions |
| `reports/ml/experiment.json` | Hash, actual counts, indices, parameters, seed and selection method |
| `reports/ml/model_comparison.png` | Validation and holdout MAE for all five candidates |
| `reports/ml/residuals.png` | Actual minus predicted prices against winning model predictions |

Metadata, metrics and pipeline share `schema_version=1` and a run-specific
`model_version`. Metadata categories, mappings and ranges come only from the
training partition. Training records installed Python and scientific library
versions. Dataset and model outputs are already ignored by the repository.
Generated reports also stay out of proposed commits. The shared `.gitignore`
does not ignore `reports/ml` outputs; the coordinator should decide whether to
ignore these generated files. Do not stage them accidentally.

Training overwrites local artifacts; stop inference during retraining. The three
files are not a transactional bundle. The loader rejects mixed identities after
an interrupted export. Keep the environment used for training: inference requires
matching NumPy, Pandas, Scikit-learn and Joblib versions and matching Python
major/minor versions. Only load trusted local Joblib files.

## Prediction interface

```python
from src.ml.predict import predict_price

price = predict_price(car_data)  # exactly the six feature keys
```

The public API validates integer inputs (excluding booleans), nonempty strings,
nonnegative mileage/displacement, positive year, metadata ranges, known categories
and brand/model membership. Zero displacement is allowed only for Electric.
The shared contract takes precedence over accepting arbitrary unseen categories:
the API raises `ValueError` for them, while the encoder handles them during
evaluation. No input contains `price_pln`.

Paths resolve relative to the repository, independently of the current working
directory. There is no model load at import time and no cache: every call reads
the current bundle, so retraining requires no cache reset. Missing artifacts
raise `FileNotFoundError`; corrupt or incompatible bundles and nonpositive or
nonfinite model outputs raise `RuntimeError`. Invalid inputs raise `ValueError`.
Successful calls return a finite positive Python `float` without clipping,
substitution or a fallback price.

## Tests and verification

```bash
python -m pytest tests/ml -v
python -m pytest
python -m ruff check src/ml tests/ml
python -m ruff format --check src/ml tests/ml
git diff --check
git status --short
```

Tests use the shared synthetic fixture and temporary destinations, without
downloads, GPU or real artifacts. They cover fold isolation, preprocessing fit
statistics, reproducibility, all five pipelines, validation-based selection,
finite metrics, artifact schemas, plotting, provenance checks, lazy loading,
version errors, unknown categories and serialization agreement (rtol 1e-10,
atol 1e-8). The notebook reuses these module functions and has no invented outputs.

Verification on 7 December 2026:

- `python -m pytest tests/ml -v`: 51 passed.
- `python -m pytest`: collection blocked by missing `streamlit` in the available
  environment (`tests/ui/test_application.py`); the full suite did not pass.
- `python -m pytest --ignore=tests/ui/test_application.py`: 56 passed.
- Both scoped Ruff checks and `git diff --check` passed.
- The training CLI help worked; the real-data command reported the absent CSV.

The available interpreter was Python 3.14.0 with NumPy 2.4.6, Pandas 3.0.6,
Scikit-learn 1.9.1, Joblib 1.6.0, Matplotlib 3.11.2, Pytest 8.3.4 and Ruff 0.15.12.
These differ from `requirements.txt`; the pinned environment was not verified.
No shared dependency file was changed. The unrelated globally installed
`pytest-asyncio` plugin emitted deprecation warnings.

## Limitations

There is no VIN or listing ID in the shared CSV. Identical-feature grouping may
merge distinct cars and cannot detect repeat listings whose features changed.
Group holdout may differ from 20% by row count. Random validation does not measure
future market performance or establish effectiveness in 2026. A winner may fail
to improve on the baseline. Linear regression can produce nonpositive prices,
which inference rejects. Metadata range/category constraints deliberately limit
inference to the observed training vocabulary. No hyperparameter search or
uncertainty interval is included in this academic MVP.
