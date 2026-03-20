import numpy as np
import pandas as pd

from .db_utils import db_connection
from .settings import TABLE_NAME


def run_cleaning():
    with db_connection() as conn:
        df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", conn)

        print("Initial Raw Dataset")
        print(f"Initial dataset size: {len(df)} rows")

        before = len(df)
        df.drop_duplicates(keep="first", inplace=True)
        after = len(df)
        print(f"Removed {before - after} duplicate rows.")

        before = len(df)
        df.dropna(subset=["brand", "model"], inplace=True)
        after = len(df)
        print(f"Removed {before - after} rows with missing brand/model.")

        for brand in df["brand"].dropna().unique():
            brand_mask = df["brand"] == brand

            if df.loc[brand_mask, "year"].isna().sum() > 0:
                mode_year = df.loc[brand_mask, "year"].mode()
                if not mode_year.empty:
                    df.loc[brand_mask & df["year"].isna(), "year"] = mode_year[0]

            if df.loc[brand_mask, "mileage"].isna().sum() > 0:
                median_mileage = df.loc[brand_mask, "mileage"].median()
                if not np.isnan(median_mileage):
                    df.loc[brand_mask & df["mileage"].isna(), "mileage"] = median_mileage

            if df.loc[brand_mask, "fuel_type"].isna().sum() > 0:
                mode_fuel = df.loc[brand_mask, "fuel_type"].mode()
                if not mode_fuel.empty:
                    df.loc[brand_mask & df["fuel_type"].isna(), "fuel_type"] = mode_fuel[0]

        if df["year"].isna().sum() > 0:
            global_year_mode = df["year"].mode()[0]
            df.loc[:, "year"] = df["year"].fillna(global_year_mode)
            print(f"Filled remaining missing 'year' with global mode: {global_year_mode}")

        if df["mileage"].isna().sum() > 0:
            global_mileage_median = df["mileage"].median()
            df.loc[:, "mileage"] = df["mileage"].fillna(global_mileage_median)
            print(f"Filled remaining missing 'mileage' with global median: {global_mileage_median}")

        mode_fuel = df["fuel_type"].mode()
        if not mode_fuel.empty:
            global_mode_fuel = mode_fuel[0]
            df.loc[:, "fuel_type"] = df["fuel_type"].fillna(global_mode_fuel)
            print(f"Filled remaining missing 'fuel_type' with global mode: {global_mode_fuel}")

        df["year"] = df["year"].astype(int)
        df["mileage"] = df["mileage"].astype(int)
        df["price"] = df["price"].astype(float)

        total_cars = len(df)
        cars_with_price = df["price"].notna().sum()
        cars_without_price = df["price"].isna().sum()
        duplicates = df.duplicated(keep="first").sum()
        missing_values = df.isna().sum()

        print("\nDataset Statistics (Post-Cleaning)")
        print(f"Total cars: {total_cars}")
        print(f"Cars with price: {cars_with_price}")
        print(f"Cars without price: {cars_without_price}")
        print(f"Duplicate rows remaining: {duplicates}\n")

        print("Missing values per column:")
        print(missing_values, "\n")

        print("Transmission Distribution")
        print(df["transmission"].value_counts(dropna=False), "\n")

        print("Fuel Type Distribution")
        print(df["fuel_type"].value_counts(dropna=False), "\n")

        print("Top Competitive Brands and Models")
        for brand in df["brand"].dropna().unique():
            brand_df = df[df["brand"] == brand]
            model_counts = brand_df["model"].value_counts()
            total_brand = len(brand_df)
            print(f"\n{brand.upper()}")
            for model, count in model_counts.items():
                print(f"  {model} : {count}")
            print(f"Total : {total_brand}")

        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        conn.commit()

        print("\nCleaning and Analysis Completed")
        print(f"Final dataset size after cleaning: {len(df)} rows.\n")
