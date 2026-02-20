from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "clean_listings.csv"
MODEL_PATH = ROOT / "model.pkl"


@st.cache_resource
def load_model() -> xgb.XGBRegressor:
    with open(MODEL_PATH, "rb") as handle:
        model = pickle.load(handle)
    return model


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def build_reference_tables(df: pd.DataFrame):
    location_ppsf = df.groupby("Location")["price_per_sqft"].median().to_dict()
    property_ppsf = df.groupby("Property Type")["price_per_sqft"].median().to_dict()
    global_ppsf = float(df["price_per_sqft"].median())

    location_medians = df.groupby("Location")["Price (KES)"].median().to_dict()
    property_medians = df.groupby("Property Type")["Price (KES)"].median().to_dict()
    global_median_price = float(df["Price (KES)"].median())

    return {
        "location_ppsf": location_ppsf,
        "property_ppsf": property_ppsf,
        "global_ppsf": global_ppsf,
        "location_medians": location_medians,
        "property_medians": property_medians,
        "global_median_price": global_median_price,
    }


def estimate_price_per_sqft(location: str, property_type: str, refs: dict) -> float:
    loc_val = refs["location_ppsf"].get(location)
    prop_val = refs["property_ppsf"].get(property_type)
    values = [v for v in [loc_val, prop_val] if v is not None]
    if values:
        return float(np.mean(values))
    return refs["global_ppsf"]


def parse_amenities(series: pd.Series) -> list[str]:
    unique_amenities = set()
    for value in series.dropna().astype(str):
        for amenity in value.split(","):
            item = amenity.strip()
            if item:
                unique_amenities.add(item)
    return sorted(unique_amenities)


def build_model_input(
    model_features: list[str],
    location: str,
    property_type: str,
    bedrooms: int,
    bathrooms: int,
    size: float,
    amenity_score: int,
    month: int,
    ppsf_guess: float,
) -> pd.DataFrame:
    payload = {feature: 0.0 for feature in model_features}

    payload["Bedrooms"] = float(bedrooms)
    payload["Bathrooms"] = float(bathrooms)
    payload["Size"] = float(size)
    payload["price_per_sqft"] = float(ppsf_guess)
    payload["amenity_score"] = float(amenity_score)
    payload["month"] = float(month)

    loc_col = f"Location_{location}"
    type_col = f"Property Type_{property_type}"
    if loc_col in payload:
        payload[loc_col] = 1.0
    if type_col in payload:
        payload[type_col] = 1.0

    return pd.DataFrame([payload], columns=model_features)


def estimate_mae_for_app(df: pd.DataFrame, model_features: list[str], _model: xgb.XGBRegressor, refs: dict) -> float:
    rows = []
    for _, row in df.iterrows():
        ppsf_guess = estimate_price_per_sqft(row["Location"], row["Property Type"], refs)
        model_row = build_model_input(
            model_features=model_features,
            location=row["Location"],
            property_type=row["Property Type"],
            bedrooms=int(row["Bedrooms"]),
            bathrooms=int(row["Bathrooms"]),
            size=float(row["Size"]),
            amenity_score=int(row["amenity_score"]),
            month=int(row["month"]),
            ppsf_guess=ppsf_guess,
        )
        rows.append(model_row.iloc[0])

    inference_df = pd.DataFrame(rows, columns=model_features)
    preds = _model.predict(inference_df)
    mae = np.mean(np.abs(df["Price (KES)"].values - preds))
    return float(mae)


def explain_drivers(size: float, amenity_score: int, location: str, property_type: str, refs: dict) -> str:
    loc_med = refs["location_medians"].get(location, refs["global_median_price"])
    type_med = refs["property_medians"].get(property_type, refs["global_median_price"])
    size_text = "larger" if size >= 2500 else "compact"
    amenity_text = "strong" if amenity_score >= 3 else "moderate" if amenity_score == 2 else "light"

    return (
        f"This estimate is mainly driven by a {size_text} home size ({int(size)} sqft), "
        f"{amenity_text} amenity profile ({amenity_score} selected), "
        f"and market benchmarks in {location} and {property_type} segments "
        f"(median prices ≈ KES {loc_med:,.0f} and KES {type_med:,.0f})."
    )


def render_pricing_app(df: pd.DataFrame, refs: dict) -> None:
    st.subheader("Pricing App")
    st.caption("Predict price and see uncertainty range")

    model = load_model()
    model_features = [str(f) for f in model.feature_names_in_]
    mae_value = estimate_mae_for_app(df, model_features, model, refs)

    locations = sorted(df["Location"].dropna().unique().tolist())
    property_types = sorted(df["Property Type"].dropna().unique().tolist())
    amenity_options = parse_amenities(df["Amenities"])

    st.subheader("Enter Property Details")
    location = st.selectbox("Location", options=locations)
    property_type = st.selectbox("Property Type", options=property_types)

    c1, c2 = st.columns(2)
    with c1:
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
        size = st.number_input("Size (sqft)", min_value=300, max_value=10000, value=1800, step=50)
    with c2:
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
        month = st.selectbox("Listing Month", options=list(range(1, 13)), index=1)

    amenities = st.multiselect("Amenities", options=amenity_options, default=[])
    amenity_score = len(amenities)

    if st.button("Predict Price", type="primary"):
        ppsf_guess = estimate_price_per_sqft(location, property_type, refs)
        model_input = build_model_input(
            model_features=model_features,
            location=location,
            property_type=property_type,
            bedrooms=int(bedrooms),
            bathrooms=int(bathrooms),
            size=float(size),
            amenity_score=amenity_score,
            month=int(month),
            ppsf_guess=ppsf_guess,
        )

        predicted_price = float(model.predict(model_input)[0])
        lower_bound = max(0.0, predicted_price - mae_value)
        upper_bound = predicted_price + mae_value

        st.success(f"Predicted Price: KES {predicted_price:,.0f}")
        st.info(f"Estimated Range (± MAE): KES {lower_bound:,.0f} — KES {upper_bound:,.0f}")
        st.write(explain_drivers(size=float(size), amenity_score=amenity_score, location=location, property_type=property_type, refs=refs))

    with st.expander("How this estimate is calculated"):
        st.markdown(
            "- Uses the trained Day 4 model (`model.pkl`).\n"
            "- Encodes location and property type to match training schema.\n"
            "- Uses a market-based `price_per_sqft` estimate from historical medians.\n"
            "- Range is based on historical app-mode MAE from `clean_listings.csv`."
        )


def render_dashboard(df: pd.DataFrame) -> None:
    st.subheader("Market Insights Dashboard")
    st.caption("Day 6 business view")

    d1, d2, d3, d4 = st.tabs(
        [
            "Median price by location",
            "Monthly price trend",
            "Price per sqft comparison",
            "Amenity impact analysis",
        ]
    )

    with d1:
        median_by_location = (
            df.groupby("Location", as_index=False)["Price (KES)"]
            .median()
            .sort_values("Price (KES)", ascending=False)
        )
        st.bar_chart(median_by_location, x="Location", y="Price (KES)")
        st.dataframe(median_by_location, use_container_width=True, hide_index=True)

    with d2:
        trend_df = df.copy()
        trend_df["Listing Date"] = pd.to_datetime(trend_df["Listing Date"], errors="coerce")
        trend_df = trend_df.dropna(subset=["Listing Date"])
        trend_df["year_month"] = trend_df["Listing Date"].dt.to_period("M").astype(str)
        monthly_trend = (
            trend_df.groupby("year_month", as_index=False)["Price (KES)"]
            .median()
            .sort_values("year_month")
        )
        st.line_chart(monthly_trend, x="year_month", y="Price (KES)")
        st.dataframe(monthly_trend, use_container_width=True, hide_index=True)

    with d3:
        ppsf_df = (
            df.groupby("Location", as_index=False)["price_per_sqft"]
            .median()
            .sort_values("price_per_sqft", ascending=False)
        )
        st.bar_chart(ppsf_df, x="Location", y="price_per_sqft")
        st.dataframe(ppsf_df, use_container_width=True, hide_index=True)

    with d4:
        amenity_df = df[["Amenities", "Price (KES)"]].copy()
        amenity_df["Amenities"] = amenity_df["Amenities"].fillna("")
        amenity_df["Amenities"] = amenity_df["Amenities"].astype(str).str.split(",")
        amenity_df = amenity_df.explode("Amenities")
        amenity_df["Amenities"] = amenity_df["Amenities"].str.strip()
        amenity_df = amenity_df[amenity_df["Amenities"] != ""]

        amenity_impact = (
            amenity_df.groupby("Amenities", as_index=False)["Price (KES)"]
            .median()
            .sort_values("Price (KES)", ascending=False)
        )
        st.bar_chart(amenity_impact, x="Amenities", y="Price (KES)")
        st.dataframe(amenity_impact, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Nairobi House Price Prediction", layout="wide")
    st.title("Nairobi House Price Prediction")

    df = load_data()
    refs = build_reference_tables(df)

    view = st.sidebar.radio("View", ["Pricing App", "Dashboard"])

    if view == "Pricing App":
        render_pricing_app(df, refs)
    else:
        render_dashboard(df)


if __name__ == "__main__":
    main()
