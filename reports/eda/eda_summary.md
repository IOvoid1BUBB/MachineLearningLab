# EDA summary — cleaned Car Prices Poland

This report uses the cleaned training-ready CSV only. Prices are historical
listing prices in PLN from the January 2022 collection window.

- Rows: `109696`
- Brands: `23`
- Models: `328`
- Fuel vocabulary: `CNG, Diesel, Electric, Gasoline, Hybrid, LPG`
- Clean CSV SHA-256: `fdbf3d3565e0113439b132dd5904da706e56dc7a41ad713efa9161b4b358f87e`

## Price distribution

See `price_distribution.png`. Central tendency from cleaned data:

- mean: `67651.10`
- std: `81610.09`
- min / 50% / max: `500.00` / `40900.00` / `2399900.00`

## Brand statistics

See `brand_median_price.png` for the most frequent brands.

## Price vs year and mileage

See `price_vs_year.png` and `price_vs_mileage.png` (8k-row sample, seed 42).
Newer cars and lower mileage tend to list higher, with wide residual spread.

## Fuel comparison

See `price_by_fuel.png`. Counts and median prices:

- `Gasoline`: n=`57321`, median=`38900.00`, mean=`64270.68`
- `Diesel`: n=`45387`, median=`43000.00`, mean=`69428.81`
- `LPG`: n=`4060`, median=`22000.00`, mean=`27205.28`
- `Hybrid`: n=`2154`, median=`128795.00`, mean=`155381.60`
- `Electric`: n=`732`, median=`153900.00`, mean=`190424.78`
- `CNG`: n=`42`, median=`25900.00`, mean=`30796.48`

## Numeric correlations

See `numeric_correlation.png`.

## Notes for modeling

- Categories were normalized during cleaning; do not invent missing fuels.
- Electric vehicles may legitimately have `engine_capacity_cm3 = 0`.
- Duplicate exact feature/target rows were removed; repeated listings without
  a stable vehicle ID may still remain.
