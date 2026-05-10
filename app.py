import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
import pickle
import os

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Car Price Prediction App")

if not os.path.exists('best_model.pkl'):
    df = pd.read_csv('https://github.com/evgpat/datasets/raw/refs/heads/main/cars_train.csv')
    df['brand'] = df['name'].apply(lambda x: x.split()[0])
    df = df.drop(columns=['name'])
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].astype(str).str.extract('(\d+\.?\d*)').astype(float)
    df['torque'] = df['torque'].astype(str).str.split('@').str[0].str.extract('(\d+\.?\d*)').astype(float)
    df['seats'] = df['seats'].astype(float)
    df = df.fillna(df.median(numeric_only=True))
    df['hp_per_liter'] = df['max_power'] / (df['engine'] / 1000)
    df['year_squared'] = df['year'] ** 2
    df['km_per_year'] = df['km_driven'] / (2024 - df['year'])
    df['power_torque'] = df['max_power'] * df['torque']
    df['log_price'] = np.log1p(df['selling_price'])
    cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    X = df.drop(['selling_price', 'log_price'], axis=1)
    y = df['log_price']
    model = Ridge(alpha=0.01)
    model.fit(X, y)
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(model, f)

with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('https://github.com/evgpat/datasets/raw/refs/heads/main/cars_train.csv')
df['brand'] = df['name'].apply(lambda x: x.split()[0])
brands = sorted(df['brand'].unique())
fuels = sorted(df['fuel'].dropna().unique())
owners = sorted(df['owner'].dropna().unique())

df_clean = df.copy()
df_clean = df_clean.drop(columns=['name'])
for col in ['mileage', 'engine', 'max_power']:
    df_clean[col] = df_clean[col].astype(str).str.extract('(\d+\.?\d*)').astype(float)
df_clean['torque'] = df_clean['torque'].astype(str).str.split('@').str[0].str.extract('(\d+\.?\d*)').astype(float)
df_clean['seats'] = df_clean['seats'].astype(float)
df_clean = df_clean.fillna(df_clean.median(numeric_only=True))
df_clean['hp_per_liter'] = df_clean['max_power'] / (df_clean['engine'] / 1000)
df_clean['year_squared'] = df_clean['year'] ** 2
df_clean['km_per_year'] = df_clean['km_driven'] / (2024 - df_clean['year'])
df_clean['power_torque'] = df_clean['max_power'] * df_clean['torque']
df_clean['log_price'] = np.log1p(df_clean['selling_price'])
cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
df_clean = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)
features = df_clean.drop(['selling_price', 'log_price'], axis=1).columns.tolist()

st.sidebar.header("Predict Price")

year = st.sidebar.number_input("Year", min_value=1983, max_value=2024, step=1)
km_driven = st.sidebar.number_input("Km driven", min_value=0, step=1)
mileage = st.sidebar.number_input("Mileage", min_value=0.0, step=0.1)
owner = st.sidebar.selectbox("Owner", owners)
engine = st.sidebar.number_input("Engine CC", min_value=0, step=1)
max_power = st.sidebar.number_input("Max power", min_value=0.0, step=0.1)
torque = st.sidebar.number_input("Torque", min_value=0.0, step=0.1)
seats = st.sidebar.selectbox("Seats", [2, 4, 5, 7, 8, 9, 14])
seller_type = st.sidebar.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
fuel = st.sidebar.selectbox("Fuel", fuels)
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])
brand = st.sidebar.selectbox("Brand", brands)

if st.sidebar.button("Predict"):
    input_data = pd.DataFrame({
        'year': [year],
        'km_driven': [km_driven],
        'mileage': [mileage],
        'engine': [engine],
        'max_power': [max_power],
        'torque': [torque],
        'seats': [seats],
        'fuel': [fuel],
        'transmission': [transmission],
        'seller_type': [seller_type],
        'owner': [owner],
        'brand': [brand]
    })
    input_data['hp_per_liter'] = input_data['max_power'] / (input_data['engine'] / 1000)
    input_data['year_squared'] = input_data['year'] ** 2
    input_data['km_per_year'] = input_data['km_driven'] / (2024 - input_data['year'])
    input_data['power_torque'] = input_data['max_power'] * input_data['torque']
    input_data = input_data.fillna(0)
    cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
    input_data = pd.get_dummies(input_data, columns=cat_cols, drop_first=True)
    input_data = input_data.reindex(columns=features, fill_value=0)
    pred_log = model.predict(input_data)
    pred = np.expm1(pred_log)
    st.sidebar.write("Predicted price:", pred[0])

st.header("Exploratory Data Analysis")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Price distribution", "Price by year", "Price by fuel", "Correlations", "Price vs km"])

with tab1:
    fig, ax = plt.subplots()
    ax.hist(df['selling_price'].dropna(), bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Price')
    st.pyplot(fig)

with tab2:
    fig, ax = plt.subplots()
    df.groupby('year')['selling_price'].mean().plot(kind='bar', ax=ax)
    ax.set_xlabel('Year')
    st.pyplot(fig)

with tab3:
    fig, ax = plt.subplots()
    df.boxplot(column='selling_price', by='fuel', ax=ax)
    ax.set_xlabel('Fuel type')
    st.pyplot(fig)

with tab4:
    fig, ax = plt.subplots()
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:8]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)

with tab5:
    fig, ax = plt.subplots()
    ax.scatter(df['km_driven'], df['selling_price'], alpha=0.5)
    ax.set_xlabel('km_driven')
    st.pyplot(fig)

st.header("Upload CSV")
uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
if uploaded_file:
    input_df = pd.read_csv(uploaded_file)
    st.write(input_df)
    if st.button("Predict CSV"):
        input_df['brand'] = input_df['name'].apply(lambda x: x.split()[0])
        input_df = input_df.drop(columns=['name'])
        for col in ['mileage', 'engine', 'max_power']:
            input_df[col] = input_df[col].astype(str).str.extract('(\d+\.?\d*)').astype(float)
        input_df['torque'] = input_df['torque'].astype(str).str.split('@').str[0].str.extract('(\d+\.?\d*)').astype(float)
        input_df['seats'] = input_df['seats'].astype(float)
        input_df = input_df.fillna(0)
        input_df['hp_per_liter'] = input_df['max_power'] / (input_df['engine'] / 1000)
        input_df['year_squared'] = input_df['year'] ** 2
        input_df['km_per_year'] = input_df['km_driven'] / (2024 - input_df['year'])
        input_df['power_torque'] = input_df['max_power'] * input_df['torque']
        input_df = input_df.fillna(0)
        cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
        input_df = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
        input_df = input_df.reindex(columns=features, fill_value=0)
        pred_log = model.predict(input_df)
        pred = np.expm1(pred_log)
        st.write("Predicted prices:", pred)

st.header("Feature Weights")
fig, ax = plt.subplots()
weights = pd.Series(model.coef_, index=features).abs().sort_values(ascending=False).head(15)
weights.plot(kind='barh', ax=ax, color='darkred')
ax.set_xlabel('Features')
plt.xticks(rotation=45, ha='right')
st.pyplot(fig)
