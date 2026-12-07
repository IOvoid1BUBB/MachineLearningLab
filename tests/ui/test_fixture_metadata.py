from datetime import date


def test_metadata_supports_form_and_provenance(metadata):
    assert type(metadata["schema_version"]) is int
    assert metadata["schema_version"] == 1
    assert isinstance(metadata["model_version"], str) and metadata["model_version"]
    assert metadata["features"] == [
        "brand",
        "model",
        "year",
        "mileage_km",
        "engine_capacity_cm3",
        "fuel_type",
    ]
    assert "price_pln" not in metadata["features"]
    assert metadata["currency"] == "PLN"
    assert "SYNTHETIC" in metadata["fixture_notice"]
    dataset = metadata["dataset"]
    assert dataset["synthetic"] is True
    for field in ("name", "source", "version", "limitations"):
        assert isinstance(dataset[field], str) and dataset[field].strip()
    start = date.fromisoformat(dataset["collected_from"])
    end = date.fromisoformat(dataset["collected_to"])
    assert start <= end
    assert metadata["input_ranges"]["year"]["max"] <= end.year
    assert set(metadata["library_versions"]) == {
        "python",
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
    }
    assert all(isinstance(v, str) and v for v in metadata["library_versions"].values())


def test_form_categories_and_brand_model_mapping(metadata, cars):
    categories = metadata["categories"]
    assert set(categories) == {"brand", "model", "fuel_type"}
    for key, values in categories.items():
        assert isinstance(values, list) and values
        assert all(isinstance(value, str) and value.strip() for value in values)
        assert len(set(values)) == len(values)
        assert {row[key] for row in cars} <= set(values)
    mapping = metadata["brand_model_mapping"]
    assert set(mapping) == set(categories["brand"])
    assert {model for models in mapping.values() for model in models} == set(categories["model"])
    for brand, models in mapping.items():
        assert models and len(models) == len(set(models))
        assert {row["model"] for row in cars if row["brand"] == brand} <= set(models)


def test_form_ranges_cover_csv(metadata, cars):
    ranges = metadata["input_ranges"]
    assert set(ranges) == {"year", "mileage_km", "engine_capacity_cm3"}
    for feature, bounds in ranges.items():
        assert set(bounds) == {"min", "max"}
        assert all(type(value) is int for value in bounds.values())
        assert 0 <= bounds["min"] <= bounds["max"]
        for row in cars:
            assert bounds["min"] <= int(row[feature]) <= bounds["max"]
