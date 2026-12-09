# Machine learning module

CarValueAI estimates **historical listing prices in PLN**. It does not estimate
current market value or transaction prices. Training is a separate CPU process;
the Streamlit application calls `src.ml.predict.predict_price` for inference.

## Implementation and current integration status

The module implements five complete regression pipelines, group-safe splitting,
training-only cross-validation, evaluation, plots, persistence and lazy inference.
The cleaned CSV is now available and its SHA-256 matches the Data Engineering
audit: `fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e`.
It contains 109,696 rows and 101,097 distinct six-feature groups. Seed 42 produces
87,601 training rows and 22,095 test rows, with no overlapping feature groups.
The final five-model real-data experiment completed on 9 December 2026. Its winning
pipeline, complete JSON artifacts and plots are available locally.
Fixture experiments belong exclusively to tests and temporary directories.

Training requires verified provenance from Data Engineering. The contract
requires collection coverage, license and download information; these cannot be
inferred reliably from the seven CSV columns. Missing values are never replaced
with invented dates or fixture provenance.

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
Each JSON model entry has separate `validation` and `test` results. To match the
application's schema-1 loader, `models/metrics.json` contains exactly `mae`,
`rmse` and `r2` per result. `reports/ml/experiment.json` additionally records MSE
for every validation and test result. Validation MSE and RMSE are independent
arithmetic fold means, so mean MSE need not equal squared mean RMSE. Undefined or
nonfinite results prevent export; JSON serialization disallows NaN/Infinity.

## Training and provenance

Run from the repository root in Bash using the project Python environment:

```bash
python -m src.ml.train --data data/processed/cars_clean.csv
```

This reads `data/processed/cars_clean.provenance.json` when present, otherwise
`reports/ml/dataset_provenance.json`. The latter is a versioned input document,
separate from ignored training outputs, without modifying the data module. To use an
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

For the supplied CSV, provenance is recorded in `reports/ml/dataset_provenance.json`
using the checked-in source audit and matching cleaned checksum. `downloaded_at`
is 7 December 2026, confirmed by the team on 8 December as "yesterday". It records
the known date, not an invented time of day. `downloaded_at_basis` records that
confirmation. January 2022 coverage uses calendar-month boundaries, not observed
dates for individual rows.

The programmatic `train_experiment(data_path, provenance, model_dir=...,
report_dir=...)` is also available to tests and the notebook. Synthetic provenance
cannot export into either default production output directory. Never label
synthetic data as real to bypass this check.

## Persistence and reports

After a successful experiment, training creates:

| Local output | Content |
|---|---|
| `models/model.joblib` | Complete fitted winning pipeline and version identities |
| `models/metrics.json` | Five models, CV/test MAE/RMSE/R² and protocol |
| `models/metadata.json` | Training-only categories, mappings, ranges, provenance and versions |
| `reports/ml/experiment.json` | All four CV/test metrics, hash, counts, indices, parameters and selection |
| `reports/ml/model_comparison.png` | Validation and holdout MAE for all five candidates |
| `reports/ml/residuals.png` | Actual minus predicted prices against winning model predictions |

Metadata, metrics and pipeline share `schema_version=1` and a run-specific
`model_version`. Metadata categories, mappings and ranges come only from the
training partition. Training records installed Python and scientific library
versions. Per the team's updated policy, CSV datasets are versioned, while
binary models and generated experiment artifacts remain local. The model outputs
are ignored by the root `.gitignore`; `reports/ml/.gitignore` excludes the three
generated ML reports. Do not force-add generated training artifacts.

Training overwrites local artifacts; stop inference during retraining. The three
files are not a transactional bundle. The loader rejects mixed identities after
an interrupted export. Keep the environment used for training: inference requires
matching NumPy, Pandas, Scikit-learn and Joblib versions and matching Python
major/minor versions. Only load trusted local Joblib files.

## Completed real-data experiment — 9 December 2026

Run identifier: `20261209T141845178158Z-fdbf3d3565e0`. The selected model is
`random_forest`, chosen by the smallest mean validation MAE before holdout
evaluation. No test-driven parameter changes or model reselection were made.

| Model | CV MAE (PLN) | Test MAE (PLN) | Test RMSE (PLN) | Test R² |
|---|---:|---:|---:|---:|
| Dummy median | 45,244.53 | 47,433.05 | 87,836.47 | -0.1276 |
| Linear regression | 22,349.06 | 22,547.68 | 38,374.56 | 0.7848 |
| Decision tree | 11,538.44 | 11,457.06 | 23,878.00 | 0.9167 |
| Random forest | **10,124.67** | **9,823.32** | **20,242.08** | **0.9401** |
| Gradient boosting | 14,298.32 | 14,541.14 | 26,370.23 | 0.8984 |

Random Forest's holdout MSE is 409,741,746.13 PLN². Its MAE is 79.29% below
the median baseline on this holdout. The residual plot shows increasing absolute
spread for more expensive cars and several large errors in both directions.
RMSE being substantially larger than MAE also signals the impact of large errors.
These observations describe this historical dataset and this split; they do not
establish performance on today's market.

The final pipeline was reloaded and its predictions on all 22,095 held-out
rows reproduced all four recorded test metrics. Recomputing the seed-42 split
reproduced every saved row index. Holdout and validation feature groups were
disjoint; metadata categories matched the training partition. All five model
metrics exactly matched the previous real-data run, without parameter changes.

A real Streamlit AppTest passed three training-observation examples from the
demo script, brand/model selection, numeric inputs, Electric displacement,
asking-price differences and percentages, a changed-mileage prediction,
the five-model dashboard and rejection of a zero asking price. The Alfa Romeo
147 estimate remains 7,527.475033126119 PLN. These are operational smoke tests,
not additional independent accuracy estimates. The older local
`reports/ml/verification.json` remains a record of the 8 December check.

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
python -m ruff check .
python -m ruff format --check .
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

Verification on 8 December 2026: all 74 repository tests passed, including the
application loader compatibility and provenance CLI tests. Notebook code cells
also executed sequentially in the project interpreter against the real artifacts,
with retraining disabled; no Jupyter kernel or fabricated cell outputs were used.
Whole-repository Ruff lint and formatting checks and `git diff --check` passed.
This environment has Pandas 2.3.3 and
Streamlit 1.52.2 installed; other versions above remain unchanged. The pinned
Python 3.11 CI environment is still separate from this local verification.

On Windows, if Pytest cannot access its default temporary directory, run from
Git Bash with a fresh temporary directory and disable the unwritable cache:

```bash
test_root=$(mktemp -d -t carvalueai-tests.XXXXXX) && python -m pytest -p no:cacheprovider --basetemp="$test_root"
```

## Final release verification — 9 December 2026

The standard command `python -m src.ml.train --data data/processed/cars_clean.csv`
completed successfully after restoring LF. The CSV digest still equals
`fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e`.
The original Kaggle v1 raw file was downloaded again, checksum-verified and
cleaned in isolation; its output was byte-identical to the working CSV.

The existing demo environment is Python 3.14.0, NumPy 2.4.6, Pandas 2.3.3,
Scikit-learn 1.9.1, Joblib 1.6.0, Matplotlib 3.11.2, Streamlit 1.52.2,
Pytest 8.3.4 and Ruff 0.15.12. Artifact inference versions match this environment.
All 83 tests pass; Ruff lint/format and local `pip check` pass. Pytest uses a
fresh temporary root because an older default temporary directory is inaccessible.
An unrelated installed pytest-asyncio plugin emits a deprecation warning.

Python 3.11 remains the clean-install/CI reference. The launcher reports
`No suitable Python runtime found` for `py -3.11`. No new Python 3.11 environment,
pinned dependency installation or training in that environment is claimed.
Use the separate environment instructions in README and retrain there after
installing the interpreter. Do not copy the Python 3.14 bundle into it.

Before retraining, the prior working bundle was copied outside the repository.
A separate final backup contains the current coherent artifacts, CSV, dataset
hash, library versions, real demo predictions and launch command. Neither backup
is staged in Git. The Streamlit server at `http://127.0.0.1:8502` answers its health
check. Browser rendering could not be verified because the embedded browser
failed to attach and access to Chrome timed out; visual inspection and the timed
team rehearsal remain manual steps.

## Limitations

There is no VIN or listing ID in the shared CSV. Identical-feature grouping may
merge distinct cars and cannot detect repeat listings whose features changed.
Group holdout may differ from 20% by row count. Random validation does not measure
future market performance or establish effectiveness in 2026. A winner may fail
to improve on the baseline. Linear regression can produce nonpositive prices,
which inference rejects. Metadata range/category constraints deliberately limit
inference to the observed training vocabulary. No hyperparameter search or
uncertainty interval is included in this academic MVP.
