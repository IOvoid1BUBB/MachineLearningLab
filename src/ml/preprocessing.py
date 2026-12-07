"""Feature schema, validation and group-safe experimental partitions."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = ["brand", "model", "year", "mileage_km", "engine_capacity_cm3", "fuel_type"]
NUMERIC_COLUMNS = ["year", "mileage_km", "engine_capacity_cm3"]
CATEGORICAL_COLUMNS = ["brand", "model", "fuel_type"]
TARGET_COLUMN = "price_pln"
RANDOM_STATE = 42


def validate_dataset(frame: pd.DataFrame) -> None:
    """Reject invalid cleaned data; cleaning remains the data module's responsibility."""
    if list(frame.columns) != FEATURE_COLUMNS + [TARGET_COLUMN]:
        raise ValueError("CSV columns must match the ordered six features followed by price_pln.")
    if frame.empty or frame.isna().any().any():
        raise ValueError("The cleaned dataset must be nonempty and contain no missing values.")
    for column in CATEGORICAL_COLUMNS:
        if not frame[column].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError(f"{column} must contain nonempty strings.")
    for column in [*NUMERIC_COLUMNS, TARGET_COLUMN]:
        series = frame[column]
        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or not np.isfinite(series.to_numpy(dtype=float)).all()
        ):
            raise ValueError(f"{column} must contain finite numeric values.")
        if column in NUMERIC_COLUMNS and (series % 1 != 0).any():
            raise ValueError(f"{column} must contain integer values.")
    if (frame[TARGET_COLUMN] <= 0).any() or (frame["year"] <= 0).any():
        raise ValueError("price_pln and year must be positive.")
    if (frame[["mileage_km", "engine_capacity_cm3"]] < 0).any().any():
        raise ValueError("Mileage and displacement must be nonnegative.")
    if ((frame["engine_capacity_cm3"] == 0) & (frame["fuel_type"] != "Electric")).any():
        raise ValueError("Zero displacement is allowed only for Electric vehicles.")


def build_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant", fill_value="__missing__", keep_empty_features=True
                ),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_COLUMNS),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ],
        sparse_threshold=1.0,
    )


def feature_groups(features: pd.DataFrame) -> np.ndarray:
    """Group identical feature tuples, even when their listing prices differ."""
    return pd.factorize(pd.MultiIndex.from_frame(features[FEATURE_COLUMNS]), sort=False)[0]


def split_dataset(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    groups = feature_groups(frame)
    if len(np.unique(groups)) < 8:
        raise ValueError("At least eight distinct feature groups are required for holdout and CV.")
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(
            frame, groups=groups
        )
    )
    if len(test) < 2:
        raise ValueError("The test partition needs at least two rows for R².")
    return train, test


def validation_folds(features: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = feature_groups(features)
    unique = np.unique(groups)
    if len(unique) < 6:
        raise ValueError("Training needs at least six feature groups for three-fold R².")
    folds = []
    for train, validation in KFold(3, shuffle=True, random_state=RANDOM_STATE).split(unique):
        folds.append(
            (
                np.flatnonzero(np.isin(groups, unique[train])),
                np.flatnonzero(np.isin(groups, unique[validation])),
            )
        )
    return folds
