# Application and UI

CarValueAI provides a local Polish Streamlit form. Run it from the repository
root after installing `requirements.txt`:

```bash
python -m streamlit run app.py
```

The form reads `models/metadata.json` to populate observed brands, dependent
models, fuel categories and numeric input ranges. It enforces the six-feature
inference contract and the fuel policy: Electric uses `0` cm³, while other fuel
types require a positive displacement. The target price is never sent as a
model feature. The application calls `src.ml.predict.predict_price(car_data)`
and displays a PLN estimate plus held-out model metrics from
`models/metrics.json`.

An optional comparison reports the estimate minus the asking price in PLN and
as a percentage of the asking price. A zero or negative asking price is rejected
so the percentage is defined. Missing, malformed or incompatible artifacts
produce a Polish explanation and the training command:

```bash
python -m src.ml.train --data data/processed/cars_clean.csv
```

Startup validates the complete pipeline and library versions before rendering.
No form, predictions or evaluation metrics are shown without valid artifacts.
Synthetic fixtures and mock predictors are used exclusively by tests.

Run the application tests with `python -m pytest tests/ui -v`.

The estimate describes historical listing prices during the collection period
shown by the app. It does not represent a current market value or transaction
price. The interface depends on the ML module and mutually compatible real
artifacts, which are delivered during integration.
