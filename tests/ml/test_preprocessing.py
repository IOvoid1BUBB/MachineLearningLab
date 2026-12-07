import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone

from src.ml.preprocessing import (
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    build_preprocessor,
    feature_groups,
    split_dataset,
    validate_dataset,
    validation_folds,
)


def test_missing_values_unknown_categories_and_target_exclusion(frame):
    features = frame[FEATURE_COLUMNS].copy()
    features.loc[0, "year"] = np.nan
    features.loc[1, "brand"] = np.nan
    preprocessor = build_preprocessor(scale_numeric=True)
    transformed = preprocessor.fit_transform(features)
    assert sparse.issparse(transformed)
    assert np.isfinite(transformed.data).all()
    unknown = features.iloc[[2]].copy()
    unknown["brand"] = "Unseen brand"
    assert preprocessor.transform(unknown).shape[1] == transformed.shape[1]
    assert all("price_pln" not in name for name in preprocessor.get_feature_names_out())
    assert set(preprocessor.transformers_[0][2]) == set(NUMERIC_COLUMNS)


def test_imputation_and_scaling_use_only_training_rows(frame):
    training = frame.iloc[:6].copy()
    training.loc[0, "mileage_km"] = np.nan
    pipeline = build_preprocessor(scale_numeric=True).fit(training)
    numeric = pipeline.named_transformers_["numeric"]
    np.testing.assert_allclose(
        numeric.named_steps["imputer"].statistics_, training[NUMERIC_COLUMNS].median()
    )
    before = numeric.named_steps["scaler"].mean_.copy()
    heldout = frame.iloc[[7]].copy()
    heldout["mileage_km"] = 999999999
    pipeline.transform(heldout)
    np.testing.assert_array_equal(before, numeric.named_steps["scaler"].mean_)


def test_duplicates_stay_together_in_holdout_and_all_folds(frame):
    duplicates = frame.copy()
    duplicates["price_pln"] += 100
    data = pd.concat([frame, duplicates], ignore_index=True)
    train, test = split_dataset(data)
    again = split_dataset(data)
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(test, again[1])
    assert len(test) / len(data) == pytest.approx(0.2, abs=0.06)
    groups = feature_groups(data)
    assert set(groups[train]).isdisjoint(groups[test])
    features = data.iloc[train][FEATURE_COLUMNS]
    training_groups = feature_groups(features)
    folds = validation_folds(features)
    repeated = validation_folds(features)
    for (fit, valid), (fit_again, valid_again) in zip(folds, repeated, strict=True):
        assert set(training_groups[fit]).isdisjoint(training_groups[valid])
        np.testing.assert_array_equal(fit, fit_again)
        np.testing.assert_array_equal(valid, valid_again)
        fitted = clone(build_preprocessor(scale_numeric=True)).fit(features.iloc[fit])
        np.testing.assert_allclose(
            fitted.named_transformers_["numeric"].named_steps["imputer"].statistics_,
            features.iloc[fit][NUMERIC_COLUMNS].median(),
        )
    assert sorted(np.concatenate([valid for _, valid in folds])) == list(range(len(features)))


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, "invalid", True])
def test_invalid_target_is_rejected(frame, value):
    frame["price_pln"] = value
    with pytest.raises(ValueError):
        validate_dataset(frame)


def test_clean_csv_contract_is_enforced(frame):
    validate_dataset(frame)
    with pytest.raises(ValueError, match="columns"):
        validate_dataset(frame.drop(columns="model"))
    frame.loc[0, "engine_capacity_cm3"] = 0
    with pytest.raises(ValueError, match="Electric"):
        validate_dataset(frame)


def test_too_few_groups_are_rejected(frame):
    with pytest.raises(ValueError, match="eight"):
        split_dataset(frame.iloc[:7])


def test_preprocessor_keeps_entirely_missing_columns(frame):
    features = frame[FEATURE_COLUMNS].copy()
    features["brand"] = np.nan
    features["engine_capacity_cm3"] = np.nan
    processor = build_preprocessor()
    transformed = processor.fit_transform(features)
    values = transformed.toarray() if sparse.issparse(transformed) else transformed
    assert np.isfinite(values).all()
    assert "numeric__engine_capacity_cm3" in processor.get_feature_names_out()
    assert "categorical__brand___missing__" in processor.get_feature_names_out()
