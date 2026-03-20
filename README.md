# Used Car Price Prediction

## Overview
This project is a simple end-to-end machine learning pipeline to estimate missing prices in used-car listings.

Main steps:
1. Scrape listings
2. Clean and analyze data
3. Train a CatBoost model
4. Predict missing prices
5. Run reference test predictions

## Current Project Structure

```text
used_car_price_prediction/
├── src/used_car_price_prediction/
│   ├── settings.py
│   ├── db_utils.py
│   ├── scraping.py
│   ├── cleaning.py
│   ├── modeling.py
│   └── cli.py
├── scripts/
│   ├── app.py
│   ├── run_scraper.py
│   ├── run_cleaning.py
│   ├── run_training.py
│   └── run_test_model.py
├── data/
│   ├── used_cars.db
│   └── usedCars_with_predicted_prices.csv
├── artifacts/
│   ├── catboost_model.cbm
│   ├── encoders.joblib
│   └── scaler.joblib
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Commands

Start CLI menu:

```bash
python scripts/app.py
```

Run each step directly:

```bash
python scripts/run_scraper.py
python scripts/run_cleaning.py
python scripts/run_training.py
python scripts/run_test_model.py
```

## CLI Menu
1. Create the dataset
2. Filter the dataset
3. Predict missing prices
4. Test the model
5. Exit

## Notes
- Database file is stored in `data/used_cars.db`.
- Trained model artifacts are stored in `artifacts/`.
- Exported dataset with predicted prices is stored in `data/usedCars_with_predicted_prices.csv`.
