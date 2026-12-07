"""Streamlit presentation for the CarValueAI prototype."""

from __future__ import annotations

from collections.abc import Callable

from src.ui.validation import (
    compare_asking_price,
    validate_car_data,
    validate_prediction,
)

FUEL_LABELS = {
    "Gasoline": "Benzyna",
    "Petrol": "Benzyna",
    "Diesel": "Diesel",
    "Hybrid": "Hybryda",
    "Electric": "Elektryczny",
    "LPG": "LPG",
    "CNG": "CNG",
}


def render_app(
    metadata: dict,
    metrics: dict,
    predictor: Callable[[dict], float],
    demo_mode: bool = False,
) -> None:
    """Render the vehicle form, estimate, optional comparison and model metrics."""
    import streamlit as st

    st.set_page_config(page_title="CarValueAI — wycena auta", page_icon="🚗")
    st.title("Szacowanie ceny samochodu")
    if demo_mode:
        st.warning(
            "TRYB DEMONSTRACYJNY — nie znaleziono prawdziwych danych ani modelu. "
            "Widoczne wyniki są przykładowe."
        )
    dataset = metadata["dataset"]
    collected_from = dataset["collected_from"]
    collected_to = dataset["collected_to"]
    st.info(
        "Wynik szacuje historyczną cenę ofertową, a nie aktualną wartość rynkową "
        "ani cenę transakcji. Dane obejmują okres "
        f"{collected_from}–{collected_to}."
    )

    categories = metadata["categories"]
    brands = categories["brand"]
    brand = st.selectbox("Marka", brands, key="brand")
    models = metadata["brand_model_mapping"][brand]
    model = st.selectbox("Model", models, key="model")
    ranges = metadata["input_ranges"]

    first_column, second_column = st.columns(2)
    with first_column:
        year = st.number_input(
            "Rok produkcji",
            min_value=ranges["year"]["min"],
            max_value=ranges["year"]["max"],
            value=ranges["year"]["min"],
            step=1,
            key="year",
        )
        mileage = st.number_input(
            "Przebieg (km)",
            min_value=ranges["mileage_km"]["min"],
            max_value=ranges["mileage_km"]["max"],
            value=ranges["mileage_km"]["min"],
            step=1000,
            key="mileage_km",
        )
    with second_column:
        fuel_type = st.selectbox(
            "Rodzaj paliwa",
            categories["fuel_type"],
            format_func=lambda value: FUEL_LABELS.get(value, value),
            key="fuel_type",
        )
        electric = fuel_type == "Electric"
        engine_range = ranges["engine_capacity_cm3"]
        if electric:
            engine_capacity = 0
            st.number_input(
                "Pojemność silnika (cm³)",
                min_value=0,
                max_value=max(engine_range["max"], 0),
                value=0,
                disabled=True,
                key="engine_capacity_cm3",
            )
            st.caption("Dla auta elektrycznego pojemność wynosi 0 cm³.")
        elif engine_range["max"] < max(engine_range["min"], 1):
            engine_capacity = 0
            st.error("Zakres danych modelu nie pozwala podać pojemności dla tego rodzaju paliwa.")
        else:
            engine_min = max(engine_range["min"], 1)
            engine_capacity = st.number_input(
                "Pojemność silnika (cm³)",
                min_value=engine_min,
                max_value=engine_range["max"],
                value=engine_min,
                step=100,
                key="engine_capacity_cm3",
            )

    asking_price_enabled = st.checkbox("Porównaj z ceną z ogłoszenia", key="compare_asking_price")
    asking_price = None
    if asking_price_enabled:
        asking_price = st.number_input(
            "Cena z ogłoszenia (zł)",
            min_value=0.0,
            value=0.0,
            step=1000.0,
            key="asking_price_pln",
            help="Wpisz kwotę większą od 0 zł.",
        )

    if st.button("Oszacuj cenę", type="primary"):
        if not electric and engine_range["max"] < max(engine_range["min"], 1):
            st.error("Nie można wykonać wyceny: zakres pojemności w metadanych jest niezgodny.")
        elif asking_price_enabled and asking_price is not None and asking_price <= 0:
            st.error("Podaj cenę z ogłoszenia większą od 0 zł albo odznacz porównanie.")
        else:
            car_data = {
                "brand": brand,
                "model": model,
                "year": int(year),
                "mileage_km": int(mileage),
                "engine_capacity_cm3": int(engine_capacity),
                "fuel_type": fuel_type,
            }
            try:
                prediction = validate_prediction(predictor(validate_car_data(car_data, metadata)))
            except ValueError as error:
                st.error(str(error))
            except FileNotFoundError:
                st.error(
                    "Brakuje pliku modelu. Uruchom trening ML i umieść artefakty "
                    "w folderze models/."
                )
            except RuntimeError as error:
                st.error(f"Nie można użyć modelu: {error}")
            else:
                st.success(f"Szacowana cena ofertowa: **{prediction:,.0f} zł**".replace(",", " "))
                if asking_price_enabled and asking_price is not None:
                    comparison = compare_asking_price(prediction, asking_price)
                    difference = comparison["difference_pln"]
                    direction = "powyżej" if difference >= 0 else "poniżej"
                    percent_difference = abs(comparison["difference_percent"])
                    st.write(
                        f"Szacunek jest {abs(difference):,.0f} zł "
                        f"({percent_difference:.1f}%) "
                        f"{direction} ceny z ogłoszenia.".replace(",", " ")
                    )

    st.subheader("Wyniki modeli")
    st.caption("MAE i RMSE podano w zł. R² nie ma jednostki; może być ujemne.")
    rows = []
    for model_metrics in metrics["models"]:
        test = model_metrics["test"]
        rows.append(
            {
                "Model": model_metrics["name"],
                "MAE (zł)": test["mae"],
                "RMSE (zł)": test["rmse"],
                "R²": test["r2"],
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Najlepszy model wybrany na walidacji: {metrics['best_model']} (MAE).")
