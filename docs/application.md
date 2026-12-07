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
produce a Polish explanation with a next step. If model artifacts are missing,
the local app opens a development demo using synthetic fixtures and a fixed
50,000 PLN placeholder. A prominent warning labels the value and metrics as
example data; they are not a prediction or experiment results. The warning is
the only interface difference in demo mode. This mode is only for checking the
interface and must not be presented as evidence about vehicle prices or model
quality.

The estimate describes historical listing prices during the collection period
shown by the app. It does not represent a current market value or transaction
price. The interface depends on the ML module and mutually compatible real
artifacts, which are delivered during integration.
