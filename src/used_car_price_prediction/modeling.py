from datetime import date

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import dump, load
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .db_utils import db_connection
from .settings import ENCODERS_PATH, MODEL_PATH, PREDICTIONS_CSV_PATH, SCALER_PATH, TABLE_NAME


def predict_car_price_ultimate(batch_df, model, encoders, scaler):
    batch_fe, features, _, _ = feature_engineering(batch_df, encoders=encoders, scaler=scaler, fit=False)
    return model.predict(batch_fe[features])


def feature_engineering(df_input, encoders=None, scaler=None, fit=False):
    df_out = df_input.copy()
    current_year = date.today().year

    df_out["car_age"] = current_year - df_out["year"]
    df_out["mileage_per_year"] = df_out["mileage"] / np.where(df_out["car_age"] == 0, 1, df_out["car_age"])

    premium_brands = [
        "MERCEDES-BENZ", "BMW", "AUDI", "PORSCHE", "LAND-ROVER",
        "JAGUAR", "VOLVO", "LEXUS", "BENTLEY", "MASERATI",
        "FERRARI", "ASTON MARTIN", "TESLA", "CADILLAC",
    ]
    df_out["is_premium"] = df_out["brand"].isin(premium_brands).astype(int)
    df_out["is_diesel"] = (df_out["fuel_type"] == "Diesel").astype(int)
    df_out["is_automatic"] = (df_out["transmission"] == "Automatic").astype(int)
    df_out["is_hybrid"] = (df_out["fuel_type"] == "Hybrid").astype(int)
    df_out["is_suv"] = (
        df_out["model"].fillna("").str.upper().str.contains("Q[0-9]|X[0-9]|GLC|X3|X5|TUCSON|SPORTAGE|KUGA|3008|5008")
    ).astype(int)

    categorical_columns = ["brand", "model", "transmission", "fuel_type"]
    if fit:
        encoders = {}
        for column in categorical_columns:
            encoder = LabelEncoder()
            df_out[column] = encoder.fit_transform(df_out[column].astype(str))
            encoders[column] = encoder
    else:
        for column in categorical_columns:
            if column in encoders:
                df_out[column] = df_out[column].apply(
                    lambda value: encoders[column].transform([value])[0]
                    if value in encoders[column].classes_
                    else len(encoders[column].classes_) // 2
                )
            else:
                df_out[column] = 0

    numeric_columns = ["year", "mileage", "car_age", "mileage_per_year"]
    if fit:
        scaler = StandardScaler()
        df_out[numeric_columns] = scaler.fit_transform(df_out[numeric_columns])
    else:
        df_out[numeric_columns] = scaler.transform(df_out[numeric_columns])

    feature_columns = [
        "brand", "model", "year", "mileage", "transmission", "fuel_type",
        "car_age", "mileage_per_year", "is_premium", "is_diesel",
        "is_automatic", "is_hybrid", "is_suv",
    ]
    return df_out, feature_columns, encoders, scaler


def run_training():
    with db_connection() as conn:
        df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", conn)

    missing_price_count = df["price"].isnull().sum()
    print(f"Vehicles: {len(df)}, Missing prices: {missing_price_count} ({missing_price_count / len(df) * 100:.1f}%)")

    df_train = df[df["price"].notnull()].copy()
    df_missing = df[df["price"].isnull()].copy()

    q05 = df_train["price"].quantile(0.05)
    q95 = df_train["price"].quantile(0.95)
    df_train = df_train[(df_train["price"] >= q05) & (df_train["price"] <= q95)]

    print(f"After cleaning: {len(df_train)} vehicles")

    df_train_fe, feature_columns, encoders, scaler = feature_engineering(df_train, fit=True)
    x_data = df_train_fe[feature_columns]
    y_data = df_train_fe["price"]

    print("\nFINAL STATISTICS:")
    print(f"Vehicles: {len(x_data)}")
    print(f"Price - Min: {y_data.min():,.0f} MAD, Max: {y_data.max():,.0f} MAD")
    print(f"Price - Median: {y_data.median():,.0f} MAD, Mean: {y_data.mean():,.0f} MAD")

    x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2, random_state=42, shuffle=True)

    print("\nTraining the model...")
    model = CatBoostRegressor(
        iterations=500,
        depth=8,
        learning_rate=0.05,
        l2_leaf_reg=3,
        random_state=42,
        verbose=100,
        early_stopping_rounds=50,
    )
    model.fit(x_train, y_train, eval_set=(x_test, y_test), plot=False)

    y_pred = model.predict(x_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    def safe_mape(y_true, pred):
        mask = (y_true != 0) & (y_true > 1000)
        if mask.sum() > 0:
            return np.mean(np.abs((y_true[mask] - pred[mask]) / y_true[mask])) * 100
        return float("inf")

    mape = safe_mape(y_test, y_pred)
    mad_to_eur = 0.091

    print("\nMODEL PERFORMANCE:")
    print(f"R² Score: {r2:.3f}")
    print(f"MAE: {mae:,.0f} MAD ({mae * mad_to_eur:,.0f} €)")
    print(f"RMSE: {rmse:,.0f} MAD ({rmse * mad_to_eur:,.0f} €)")
    print(f"MAPE: {mape:.1f}%")
    print(f"Accuracy: {max(0, 100 - mape):.1f}%")

    importance = model.feature_importances_
    importance_pct = 100 * importance / importance.sum()
    feature_importance = pd.DataFrame({"Feature": x_data.columns, "Importance (%)": importance_pct}).sort_values(
        "Importance (%)", ascending=False
    )

    print("\nTOP 10 MOST IMPORTANT FEATURES:")
    print(feature_importance.head(10).to_string(index=False))

    if not df_missing.empty:
        print(f"\nPredicting missing prices for {len(df_missing)} vehicles...")
        df_missing["price"] = predict_car_price_ultimate(df_missing, model, encoders, scaler)
        print("Prediction done")

    df_final = pd.concat([df_train, df_missing], ignore_index=True)
    df_final.to_csv(PREDICTIONS_CSV_PATH, index=False)
    print(f"Full export: {len(df_final)} saved vehicles with prices")

    model.save_model(MODEL_PATH)
    dump(encoders, ENCODERS_PATH)
    dump(scaler, SCALER_PATH)

    print("\nFINAL MODEL REPORT:")
    print(f"   - {len(x_data):,} vehicles analyzed")
    print(f"   - R² = {r2:.3f}")
    print(f"   - Mean Absolute Error: {mae:,.0f} MAD")
    print(f"   - Accuracy: {max(0, 100 - mape):.1f}%")


def run_reference_predictions():
    print("Loading model...")
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))

    encoders = load(ENCODERS_PATH)
    scaler = load(SCALER_PATH)

    print("REFERENCE PREDICTIONS\n")

    test_cars = [
        {"brand": "RENAULT", "model": "Clio", "year": 2020, "mileage": 40000, "transmission": "Manual", "fuel_type": "Diesel"},
        {"brand": "VOLKSWAGEN", "model": "Golf 7", "year": 2018, "mileage": 60000, "transmission": "Manual", "fuel_type": "Diesel"},
        {"brand": "DACIA", "model": "Sandero", "year": 2022, "mileage": 20000, "transmission": "Manual", "fuel_type": "Gasoline"},
        {"brand": "MERCEDES-BENZ", "model": "Classe C", "year": 2021, "mileage": 25000, "transmission": "Automatic", "fuel_type": "Diesel"},
        {"brand": "PEUGEOT", "model": "3008", "year": 2020, "mileage": 45000, "transmission": "Automatic", "fuel_type": "Diesel"},
    ]

    def predict_single_car(car_dict):
        df_car = pd.DataFrame([car_dict])
        predicted = predict_car_price_ultimate(df_car, model, encoders, scaler)[0]
        mad_to_eur = 0.091
        return predicted, predicted * mad_to_eur

    for car in test_cars:
        price_mad, price_eur = predict_single_car(car)
        print(f"{car['brand']:12} {car['model']:10} {car['year']} | {car['mileage']:6,} km")
        print(f"  {price_mad:>8,.0f} MAD  ≈ {price_eur:>7,.0f} EUR\n")
