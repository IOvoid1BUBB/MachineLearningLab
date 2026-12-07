# CarValueAI

CarValueAI is an academic MVP for estimating historical used-car listing prices
in Poland from six vehicle attributes. The project is intended for a course
demonstration on 10 December 2026.

Task 0 provides configuration, contracts, synthetic fixtures and contract tests.
Data cleaning, EDA, model training, prediction and the Polish Streamlit interface
are planned work and are not implemented yet.

## Objectives and stack

- Prepare and explore vehicle data with Pandas, NumPy, Matplotlib and Seaborn.
- Compare regression models with Scikit-learn and persist a complete pipeline with Joblib.
- Expose predictions through a local Streamlit interface without a separate backend.
- Validate the project with Pytest and Ruff.

## Repository structure

```text
.github/workflows/ci.yml    Lint, formatting and fixture tests
assets/                     Future application assets
data/raw/, data/processed/  Local datasets, excluded from Git
docs/                       Architecture and shared data contract
models/                     Local generated artifacts, excluded from Git
reports/eda/, reports/ml/   Future analysis and evaluation reports
src/data/, src/ml/, src/ui/ Module packages, no business logic yet
tests/data/, ml/, ui/       Contract tests and future module tests
tests/fixtures/             Synthetic development data only
```

See [architecture](docs/architecture.md), [data contract](docs/data-contract.md),
[agent rules](AGENTS.md) and the existing [implementation plan](IMPLEMENTATION_PLAN.md).
The contract documents the Task 0 differences from the unchanged plan.

## Installation

Use Python 3.11 or newer; Python 3.11 is the shared reference version used by CI.
Run the following from the repository root in Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux/macOS, activate the environment with:

```bash
source .venv/bin/activate
```

Direct dependencies are pinned in `requirements.txt`; transitive dependencies are
resolved by pip, so this is not a complete environment lockfile. Use the same
Python and library versions for training and loading Joblib artifacts.

## Verification

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
git diff --check
```

CI runs the same Python checks on Python 3.11 for pushes and pull requests.
Tests require no real dataset, model, network access, secrets, GPU or training.

## Planned application startup

After the Application & UI module provides `app.py` and the ML module provides
compatible real artifacts, the intended command is:

```bash
python -m streamlit run app.py
```

This command cannot start an application at the Task 0 stage.

## Dataset and prediction limitations

The implementation plan identifies Car Prices Poland on Kaggle as the intended
historical source, with collection reported as January 2022. Source, license,
units, checksum and time coverage must be verified during the data task before
real training. No real dataset has been downloaded for Task 0.

Predictions will estimate historical advertised prices in PLN, not current market
values or transaction prices. A random held-out split cannot establish accuracy
on the 2026 market. Duplicate listings and missing vehicle identifiers may also
limit evaluation reliability.

Everything in `tests/fixtures/` is synthetic and for development/tests only.
Example metric values are invented schema examples, never experiment results.
Fixtures must not be copied to production artifact paths or silently substituted
for missing models. Load only trusted, locally generated Joblib files.
