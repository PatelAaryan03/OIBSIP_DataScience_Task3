import streamlit as st
import pandas as pd
from pathlib import Path
import joblib


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def build_input_df(features):
    # Basic inputs expected by dataset
    st.sidebar.header('Car features')
    Present_Price = st.sidebar.number_input('Present Price (lakhs)', min_value=0.0, value=5.0)
    Driven_kms = st.sidebar.number_input('Kilometers Driven', min_value=0, value=20000)
    Year = st.sidebar.number_input('Year of purchase', min_value=1990, max_value=2025, value=2015)
    Owner = st.sidebar.selectbox('Number of previous owners', [0,1,2,3])
    Fuel_Type = st.sidebar.selectbox('Fuel Type', ['Petrol','Diesel','CNG'])
    Seller_type = st.sidebar.selectbox('Seller Type', ['Dealer','Individual'])
    Transmission = st.sidebar.selectbox('Transmission', ['Manual','Automatic'])

    age = 2020 - Year
    base = {
        'Present_Price': Present_Price,
        'Driven_kms': Driven_kms,
        'Owner': Owner,
        'Age': age
    }

    df = pd.DataFrame([base])

    # add dummies
    for col in features:
        if col.startswith('Fuel_Type_'):
            val = col.split('Fuel_Type_')[-1]
            df[col] = 1 if Fuel_Type == val else 0
        if col.startswith('Seller_type_'):
            val = col.split('Seller_type_')[-1]
            df[col] = 1 if Seller_type == val else 0
        if col.startswith('Transmission_'):
            val = col.split('Transmission_')[-1]
            df[col] = 1 if Transmission == val else 0

    # ensure all features present
    for f in features:
        if f not in df.columns:
            df[f] = 0

    # reorder
    df = df[features]
    return df


def main():
    st.title('Car Price Predictor')
    root = Path(__file__).resolve().parents[1]
    model_path = root / 'models' / 'best_model.pkl'

    if not model_path.exists():
        st.error('Model not found. Run training first (`python src/train.py`).')
        return

    obj = load_model(model_path)
    model = obj['model']
    features = obj['features']

    input_df = build_input_df(features)

    if st.button('Predict'):
        pred = model.predict(input_df)[0]
        st.success(f'Predicted Selling Price (lakhs): {pred:.2f}')


if __name__ == '__main__':
    main()
