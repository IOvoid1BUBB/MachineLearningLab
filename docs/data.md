# Data module notes

Owner scope: `src/data/`, `data/`, `notebooks/01_exploratory_analysis.ipynb`,
`reports/eda/`, `tests/data/`, and this document.

## Source verification

| Field | Value |
|---|---|
| Dataset | Car Prices Poland |
| Publisher | Aleksandr Glotov |
| Authoritative source | [Kaggle dataset](https://www.kaggle.com/datasets/aleksandrglotov/car-prices-poland) |
| Kaggle API view | `https://www.kaggle.com/api/v1/datasets/view/aleksandrglotov/car-prices-poland` |
| Version | `1` (only published version as of project setup) |
| Declared license (Kaggle metadata) | **CC0: Public Domain** |
| Collection window | January 2022 (publisher description) |
| Raw file | `Car_Prices_Poland_Kaggle.csv` |
| Expected raw SHA-256 | `bc21a10a36453c0374f2a175f9afe2ec2a64b8127a3fb33e5e476b9e81032641` |
| Observed raw rows | `117927` |
| Production year range in raw file | `1945`–`2022` |

The Hugging Face mirror
[`jason1966/aleksandrglotov_car-prices-poland`](https://huggingface.co/datasets/jason1966/aleksandrglotov_car-prices-poland)
exposes a byte-identical CSV preview convenience copy, but marks license as
`unknown`. **Do not cite the HF mirror as the license authority.** License claims
in this project refer only to the Kaggle publisher metadata above. That metadata
is the publisher's declaration for the uploaded archive; it is not an independent
legal audit of the original listing website.

### Units and schema (raw)

Observed header after dropping the anonymous export index:

```text
mark,model,generation_name,year,mileage,vol_engine,fuel,city,province,price
```

Interpreted units for this MVP:

- `price` → historical listing price in **PLN**
- `mileage` → **km**
- `vol_engine` → engine displacement in **cm³**
- `year` → production year

The raw file does not encode per-row listing timestamps. Coverage dates for
provenance are therefore the publisher collection month (2022-01).

## Download instructions

Preferred (authoritative) download with the [Kaggle API](https://www.kaggle.com/docs/api):

```bash
mkdir -p data/raw
kaggle datasets download -d aleksandrglotov/car-prices-poland \
  --dataset-version 1 -p data/raw --unzip
sha256sum data/raw/Car_Prices_Poland_Kaggle.csv
```

The digest must equal
`bc21a10a36453c0374f2a175f9afe2ec2a64b8127a3fb33e5e476b9e81032641`.

Optional convenience mirror (checksum still mandatory):

```bash
curl -L \
  "https://huggingface.co/datasets/jason1966/aleksandrglotov_car-prices-poland/resolve/main/Car_Prices_Poland_Kaggle.csv" \
  -o data/raw/Car_Prices_Poland_Kaggle.csv
sha256sum data/raw/Car_Prices_Poland_Kaggle.csv
```

Raw and processed CSVs stay outside Git (see `.gitignore`).

## Cleaning contract

Target path: `data/processed/cars_clean.csv`

| Raw column | Clean column | Notes |
|---|---|---|
| `mark` | `brand` | stripped nonempty string |
| `model` | `model` | stripped nonempty string |
| `year` | `year` | integer in `[1945, 2022]` |
| `mileage` | `mileage_km` | integer `>= 0` |
| `vol_engine` | `engine_capacity_cm3` | integer `>= 0`; `0` only for `Electric` |
| `fuel` | `fuel_type` | deterministically normalized English label |
| `price` | `price_pln` | finite numeric `> 0` |

Dropped from the MVP feature set: anonymous index, `generation_name`, `city`,
`province`.

### Missingness audit (raw v1)

Observed null counts on the verified raw file before cleaning:

| Raw column | Missing | Rate | MVP handling |
|---|---:|---:|---|
| `mark`, `model`, `year`, `mileage`, `vol_engine`, `fuel`, `price`, `city`, `province` | `0` | `0` | mapped / validated |
| `generation_name` | `30085` | `0.255113` | dropped from MVP features |

There are **no nulls** in the seven mapped predictors/target. The practical gap is
zero displacement:

| Case | Count | Action |
|---|---:|---|
| `vol_engine == 0` total | `1248` | split by fuel |
| Electric zeros | `873` | kept as valid `engine_capacity_cm3 = 0` |
| Non-electric zeros | `375` | dropped (invalid combustion displacement) |

Learned predictor imputation remains an ML-training concern. The exported cleaned
CSV follows the shared non-null contract, so unrecoverable gaps are dropped and
counted in the row audit rather than written as empty cells.

Cleaning rules implemented in `src/data/cleaner.py`:

1. Map and type-coerce source columns; record raw and mapped missingness.
2. Drop rows with missing required text fields.
3. Drop non-positive / non-finite targets.
4. Drop invalid years and negative/non-integer mileage.
5. For `Electric`, missing displacement becomes `0`. Valid electric zeros are kept.
6. Drop combustion rows with missing or zero displacement. The shared output
   contract requires a non-null integer displacement; learned imputation of
   predictors remains an ML-training concern for future nullable inputs, not for
   this exported CSV.
7. Normalize fuels with a fixed alias table (`Gasoline`, `Diesel`, `LPG`, `CNG`,
   `Hybrid`, `Electric`); unknown nonempty labels are Title-Cased, never invented
   from blank values.
8. Drop exact duplicates over all seven clean columns.
9. Export UTF-8, comma-separated, decimal point, header in contract order, no index.

## Reproduce cleaned data and EDA

```bash
python -m src.data verify-raw
python -m src.data prepare
python -m src.data eda
# or in one step:
python -m src.data all
```

`prepare` prints a JSON row audit, the cleaned CSV path and the cleaned-file
SHA-256. Hand the path plus checksum to Person 2; do not commit the dataset.

Notebook entry point: `notebooks/01_exploratory_analysis.ipynb` (thin wrapper over
`src.data.analysis`). Charts and a short write-up land in `reports/eda/`.

## Latest local cleaning audit

Observed after `python -m src.data all` on the verified raw file:

| Metric | Value |
|---|---|
| `rows_raw` | `117927` |
| `rows_clean` | `109696` |
| `rows_dropped` | `8231` |
| mapped-schema nulls (7 columns) | `0` |
| raw `generation_name` nulls | `30085` (column unused in MVP) |
| dropped invalid engines | `375` (non-electric zero displacement) |
| dropped exact duplicates | `7856` |
| Electric with zero displacement kept | `873` before final dedup |
| Fuel vocabulary | `CNG`, `Diesel`, `Electric`, `Gasoline`, `Hybrid`, `LPG` |
| Brand / model counts | `23` / `328` |
| Year range | `1945`–`2022` |
| Clean CSV SHA-256 | `fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e` |

Brand and model strings keep the publisher casing after whitespace normalization
(typically lowercase brands in this archive). Re-run `prepare` after any cleaning
change and refresh the checksum before handing off to Person 2.

## Handoff checklist for Person 2

- Local file: `data/processed/cars_clean.csv`
- Schema: `docs/data-contract.md`
- Cleaning audit + cleaned SHA-256: CLI JSON from `python -m src.data prepare`
- Current cleaned SHA-256: `fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e`
- Provenance limits: January 2022 listings; historical asking prices only
