# Synthetic fixtures

Every file here is for development and tests only. CSV rows are invented vehicle
examples, and JSON metrics are invented schema examples, not experiment results.
`fixture_notice` and `dataset.synthetic` identify the JSON examples explicitly.
The synthetic collection dates do not establish the real dataset's coverage.

- `sample_cars.csv`: expected cleaned CSV structure and diverse valid values.
- `raw_cars_dirty.csv`: synthetic dirty source rows for cleaning unit tests only.
- `sample_metrics.json`: separate validation/test results, with no real training.
- `sample_metadata.json`: compatible categories, ranges, provenance and versions.

Never copy these files to `data/processed/` or `models/`, use them as a production
fallback, or present their prices or metrics as real evidence. UI tests may inject
a test-local mock implementing `predict_price(car_data: dict) -> float`.
