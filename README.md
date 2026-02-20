# Nairobi House Pricing App (Day 5 MVP)

This is a Streamlit pricing app that uses the trained model in `model.pkl` and cleaned dataset in `data/clean_listings.csv`.

It now includes:
- `Pricing App` view (Day 5)
- `Dashboard` view (Day 6)

## Run locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the app:

```bash
streamlit run app.py
```

## Inputs

- Location
- Property Type
- Bedrooms
- Bathrooms
- Size (sqft)
- Amenities
- Listing Month

## Outputs

- Predicted price (KES)
- Estimated range (± MAE)
- Short driver explanation

## Dashboard pages

- Median price by location
- Monthly price trend
- Price per sqft comparison
- Amenity impact analysis
