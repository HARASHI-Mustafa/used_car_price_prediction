from config import *
from datetime import datetime

# PREDICTION FUNCTION
def predict_car_price_ultimate(batch_df, model, encoders, scaler):
    batch_fe, features, _, _ = feature_engineering(batch_df, encoders=encoders, scaler=scaler, fit=False)
    predicted = model.predict(batch_fe[features])
    return predicted

# Common feature engineering for training and prediction
def feature_engineering(df_input, encoders=None, scaler=None, fit=False):
    df_out = df_input.copy()
    current_year = datetime.now().year

    # New features
    df_out['car_age'] = current_year - df_out['year']
    df_out['mileage_per_year'] = df_out['mileage'] / np.where(df_out['car_age'] == 0, 1, df_out['car_age'])

    premium_brands = [
        'MERCEDES-BENZ', 'BMW', 'AUDI', 'PORSCHE', 'LAND-ROVER',
        'JAGUAR', 'VOLVO', 'LEXUS', 'BENTLEY', 'MASERATI',
        'FERRARI', 'ASTON MARTIN', 'TESLA', 'CADILLAC'
    ]
    df_out['is_premium'] = df_out['brand'].isin(premium_brands).astype(int)
    df_out['is_diesel'] = (df_out['fuel_type'] == 'Diesel').astype(int)
    df_out['is_automatic'] = (df_out['transmission'] == 'Automatic').astype(int)
    df_out['is_hybrid'] = (df_out['fuel_type'] == 'Hybrid').astype(int)
    df_out['is_suv'] = df_out['model'].fillna('').str.upper().str.contains(
        'Q[0-9]|X[0-9]|GLC|X3|X5|TUCSON|SPORTAGE|KUGA|3008|5008'
    ).astype(int)

    categorical_cols = ['brand', 'model', 'transmission', 'fuel_type']
    if fit:
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            df_out[col] = le.fit_transform(df_out[col].astype(str))
            encoders[col] = le
    else:
        for col in categorical_cols:
            if col in encoders:
                df_out[col] = df_out[col].apply(
                    lambda x: encoders[col].transform([x])[0] if x in encoders[col].classes_
                    else len(encoders[col].classes_) // 2
                )
            else:
                df_out[col] = 0

    num_cols = ['year', 'mileage', 'car_age', 'mileage_per_year']
    if fit:
        scaler = StandardScaler()
        df_out[num_cols] = scaler.fit_transform(df_out[num_cols])
    else:
        df_out[num_cols] = scaler.transform(df_out[num_cols])

    features = [
        'brand', 'model', 'year', 'mileage', 'transmission', 'fuel_type',
        'car_age', 'mileage_per_year', 'is_premium', 'is_diesel',
        'is_automatic', 'is_hybrid', 'is_suv'
    ]
    return df_out, features, encoders, scaler

def main():
    # Load data
    with get_db_connection() as conn:
        df = pd.read_sql_query("SELECT * FROM usedCars", conn)

    print(f"Vehicles: {len(df)}, Missing prices: {df['price'].isnull().sum()} "
          f"({df['price'].isnull().sum() / len(df) * 100:.1f}%)")

    # PREPROCESSING
    df_labeled = df[df['price'].notnull()].copy()
    df_missing = df[df['price'].isnull()].copy()

    # Outlier removal
    q05 = df_labeled['price'].quantile(0.05)
    q95 = df_labeled['price'].quantile(0.95)
    df_labeled = df_labeled[(df_labeled['price'] >= q05) & (df_labeled['price'] <= q95)]

    print(f"After outlier removal: {len(df_labeled)} vehicles")

    # Split BEFORE feature engineering to avoid data leakage
    df_labeled_train, df_labeled_test = train_test_split(
        df_labeled, test_size=0.2, random_state=42, shuffle=True
    )

    # Feature engineering (fit encoders + scaler on train only)
    df_train_fe, features, encoders, scaler = feature_engineering(df_labeled_train, fit=True)

    # Transform test set and missing-price dataset using fitted encoders/scaler
    df_test_fe, _, _, _ = feature_engineering(df_labeled_test, encoders=encoders, scaler=scaler, fit=False)

    X_train = df_train_fe[features]
    y_train = df_train_fe['price']
    X_test = df_test_fe[features]
    y_test = df_test_fe['price']

    print("\nFINAL STATISTICS (Training Set):")
    print(f"Vehicles: {len(X_train)}")
    print(f"Price - Min: {y_train.min():,.0f} MAD, Max: {y_train.max():,.0f} MAD")
    print(f"Price - Median: {y_train.median():,.0f} MAD, Mean: {y_train.mean():,.0f} MAD")

    # CROSS VALIDATION
    print("\nRunning Cross-Validation...")
    cv_model = CatBoostRegressor(
        iterations=200, # Reduced for faster CV
        depth=6,
        learning_rate=0.1,
        random_state=42,
        verbose=0
    )
    cv_scores = cross_val_score(cv_model, X_train, y_train, cv=5, scoring='r2')
    print(f"Cross-Validation R² Scores: {cv_scores}")
    print(f"Mean CV R²: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

    # TRAINING CATBOOST
    print("\nTraining the final model...")
    final_model = CatBoostRegressor(
        iterations=500,
        depth=8,
        learning_rate=0.05,
        l2_leaf_reg=3,
        random_state=42,
        verbose=100,
        early_stopping_rounds=50
    )
    final_model.fit(X_train, y_train, eval_set=(X_test, y_test), plot=False)

    # EVALUATION
    y_pred = final_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    def safe_mape(y_true, y_pred):
        mask = (y_true != 0) & (y_true > 1000)
        if mask.sum() > 0:
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return float('inf')

    mape = safe_mape(y_test, y_pred)
    mad_to_eur = 0.091

    print("\nMODEL PERFORMANCE:")
    print(f"R² Score: {r2:.3f}")
    print(f"MAE: {mae:,.0f} MAD ({mae * mad_to_eur:,.0f} €)")
    print(f"RMSE: {rmse:,.0f} MAD ({rmse * mad_to_eur:,.0f} €)")
    print(f"MAPE: {mape:.1f}%")
    print(f"Accuracy: {max(0, 100 - mape):.1f}%")

    # FEATURE IMPORTANCE
    importance = final_model.feature_importances_
    importance_pct = 100 * importance / importance.sum()
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Importance (%)': importance_pct
    }).sort_values('Importance (%)', ascending=False)

    print("\nTOP 10 MOST IMPORTANT FEATURES:")
    print(feature_importance.head(10).to_string(index=False))

    # HANDLE CARS WITHOUT PRICES
    if not df_missing.empty:
        print(f"\nPredicting missing prices for {len(df_missing)} vehicles...")
        df_missing['price'] = predict_car_price_ultimate(df_missing, final_model, encoders, scaler)
        print(f"Prediction done")

    # # Rounding function
    # def round_to_nearest_5000(x):
    #     return int(round(x / 5000.0) * 5000)

    # df_missing['price'] = df_missing['price'].apply(round_to_nearest_5000)

    # MERGE THE DATASETS
    df_final = pd.concat([df_labeled, df_missing], ignore_index=True)
    df_final.to_csv("usedCars_with_predicted_prices.csv", index=False)
    print(f"Full export: {len(df_final)} saved vehicles with prices")

    # SAVE MODEL & ENCODERS
    final_model.save_model("catboost_model.cbm")
    dump(encoders, "encoders.joblib")
    dump(scaler, "scaler.joblib")

    print("\nFINAL MODEL REPORT:")
    print(f"   - {len(X_train) + len(X_test):,} vehicles analyzed")
    print(f"   - R² = {r2:.3f}")
    print(f"   - Mean Absolute Error: {mae:,.0f} MAD")
    print(f"   - Accuracy: {max(0, 100 - mape):.1f}%")

if __name__ == "__main__":
    main()
