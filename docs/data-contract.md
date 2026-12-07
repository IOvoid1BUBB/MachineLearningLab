# Shared data and artifact contract

This is the Task 0 integration contract for all modules. Examples under
`tests/fixtures/` are synthetic, exclusively for development and tests. They are
not real listings, trained artifacts or experimental results.

## Cleaned CSV

Path: `data/processed/cars_clean.csv`. Encoding UTF-8; comma delimiter; dot decimal
separator; header in the exact order below; no exported DataFrame index.

| Column | Type | Meaning and constraints |
|---|---|---|
| `brand` | string | Nonempty manufacturer |
| `model` | string | Nonempty vehicle model |
| `year` | integer | Positive production year, no later than dataset coverage end year |
| `mileage_km` | integer | Nonnegative mileage in kilometers |
| `engine_capacity_cm3` | integer | Nonnegative displacement in cm³; zero allowed only for Electric |
| `fuel_type` | string | Nonempty normalized fuel category |
| `price_pln` | positive numeric | Finite historical listing price in PLN; target only |

All fields are required and non-null. Normalize categories deterministically and
document the resulting vocabulary; this contract does not impose a universal
list of brands or fuels. Source headers may differ and require mapping during
data preparation. No cleaning or mapping is implemented in Task 0.

`price_pln` must never be included in the model's input features. Feature order is
`brand`, `model`, `year`, `mileage_km`, `engine_capacity_cm3`, `fuel_type`.

## Prediction API (planned, not implemented)

Location: `src/ml/predict.py`.

```python
def predict_price(car_data: dict) -> float:
    ...
```

```json
{
  "brand": "BMW",
  "model": "3 Series",
  "year": 2018,
  "mileage_km": 145000,
  "engine_capacity_cm3": 1998,
  "fuel_type": "Gasoline"
}
```

Accept exactly the six feature keys, excluding the target. Validate types,
finite numeric values, ranges and brand/model membership against metadata.
Booleans are not integer inputs. Return a finite positive Python `float` in PLN.
Invalid inputs raise `ValueError`; absent artifacts raise `FileNotFoundError`;
corrupt/incompatible artifacts raise a readable `RuntimeError`. The UI translates
these failures to Polish and never substitutes a made-up prediction.

## Artifact versions and pipeline

- `schema_version`: integer `1` in both JSON documents. Increment when the contract
  changes incompatibly; consumers reject unsupported versions.
- `model_version`: nonempty string identifying one training run (for example a
  timestamp plus a short dataset digest). It must match in both JSON files.
- `artifact_versions`: metadata object with exactly `model.joblib`, `metrics.json`
  and `metadata.json` keys, all set to the same `model_version`.
- Attach `model_version_` and `schema_version_` to the fitted pipeline before
  saving so the loader can compare its identity with both JSON files. Reject
  mismatched/missing identities before prediction.

`models/model.joblib` contains the complete fitted Scikit-learn `Pipeline`,
including preprocessing and the final regressor. Fit preprocessing only on
training data. Record library versions in metadata and use matching versions at
load time. Only load trusted local Joblib files. Task 0 produces no binary model.

## Metrics JSON

Path: `models/metrics.json`. The executable structure example is
`tests/fixtures/sample_metrics.json`; its numbers are synthetic placeholders.

| Field | Type / semantics |
|---|---|
| `schema_version` | Integer `1` |
| `model_version` | Shared run identifier |
| `best_model` | Name of one entry in `models` |
| `selection_metric` | `mae`, minimized over validation results |
| `evaluation` | Object describing validation and test protocols |
| `models` | Nonempty list of model objects |

Each model object contains a unique `name`, `validation` and `test`. Each result
object contains finite numeric `mae`, `rmse`, `r2`. MAE and RMSE are nonnegative,
in PLN; R² is unitless, may be negative and is at most 1.

`evaluation` contains `random_state: 42`, `test_size: 0.2`,
`validation: "3-fold CV on training partition"`, `test: "held-out 20%"`.
Validation metrics are arithmetic means across the same three shuffled training
folds (seed 42) for all models. Test metrics use the untouched 20% after selection
and fitting on the training 80%. Never select or tune using test metrics. The
fixture shows structure only; it is not evidence that these experiments ran.
In schema 1, publish metrics only when all required results are available; do not
write null, NaN or Infinity as substitutes for missing experiment results.

## Metadata JSON

Path: `models/metadata.json`. See `tests/fixtures/sample_metadata.json`.

| Field | Type / semantics |
|---|---|
| `schema_version`, `model_version` | Versions described above |
| `features` | Ordered list of the six input column names; never the target |
| `categories` | Object with nonempty unique string lists for `brand`, `model`, `fuel_type` |
| `brand_model_mapping` | Every brand mapped to its nonempty list of valid models |
| `input_ranges` | `year`, `mileage_km`, `engine_capacity_cm3`, each with integer `min` and `max` |
| `dataset` | Provenance object described below |
| `currency` | `PLN` |
| `artifact_versions` | File-to-run-version mapping described above |
| `library_versions` | Versions of Python, NumPy, Pandas, Scikit-learn and Joblib |

`dataset` contains nonempty `name`, `source`, `version`, `collected_from`,
`collected_to`, `limitations`, and a boolean `synthetic`. Dates use ISO `YYYY-MM-DD`;
they describe collection coverage, not production years or download dates.
For real data, additionally supply `sha256` (64 lowercase hexadecimal characters
of the processed CSV), `license`, `downloaded_at` and `row_count` (positive integer).
Real provenance must be verified; do not copy synthetic fixture provenance.

Categories, brand/model mapping and inclusive numeric ranges come only from the
training partition. Mapping keys equal the brand categories; the union of mapped
models equals the model categories. Numeric ranges satisfy `min <= max`; the
maximum year cannot exceed the collection end year. Range validation also keeps
the fuel/displacement constraint from the CSV contract.

These fields allow Streamlit to build selectors dynamically, filter models by
brand, validate numbers and explain the age and limitations of the source.
Only the fixture has the top-level `fixture_notice` marker; real artifacts must
not contain it and real metadata must set `dataset.synthetic` to `false`.

## Task 0 decisions versus the unchanged implementation plan

The current task takes precedence for integration: displacement is a required
integer rather than nullable; use zero for Electric, never invent a combustion
engine displacement. Handling missing source displacement is deferred to the
data task and must comply with this output contract. JSON uses `model_version`
and `best_model` instead of `artifact_version` and `selected_model`. Schema 1
requires complete metrics rather than nullable results. All generated files in
`models/` stay outside Git; small synthetic JSON fixtures remain versioned.
No person assignments from the plan are repeated or changed here.
