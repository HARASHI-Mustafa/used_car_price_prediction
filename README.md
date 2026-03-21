# Used Car Price Prediction

A lightweight end-to-end machine learning project that predicts missing prices in used-car listings.

The project is intentionally simple and script-driven:
- Scrape listings into SQLite
- Clean and normalize the dataset
- Train a CatBoost regressor
- Predict missing prices and export results
- Run reference inference examples

## Project Structure

```text
used_car_price_prediction/
├── src/used_car_price_prediction/
│   ├── __init__.py
│   ├── settings.py        # Paths and runtime settings
│   ├── db_utils.py        # SQLite connection utility
│   ├── scraping.py        # Data collection from listings website
│   ├── cleaning.py        # Data cleaning and analysis
│   ├── modeling.py        # Training + inference logic
│   └── cli.py             # Interactive menu workflow
├── scripts/
│   ├── app.py             # Main CLI entrypoint
│   ├── run_scraper.py
│   ├── run_cleaning.py
│   ├── run_training.py
│   └── run_test_model.py
├── data/                  # Runtime data outputs (DB/CSV)
├── artifacts/             # Trained model and preprocessing artifacts
├── tests/                 # Minimal smoke tests
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── README.md
```

## Installation

### 1) Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

For development tools (tests/lint/format):

```bash
pip install -r requirements-dev.txt
```

## Usage

### Interactive CLI

```bash
python scripts/app.py
```

### Run each pipeline stage directly

```bash
python scripts/run_scraper.py
python scripts/run_cleaning.py
python scripts/run_training.py
python scripts/run_test_model.py
```

## Data Pipeline

### 1) Scraping
- Collects car listings from the configured marketplace URL.
- Extracts fields: brand, model, year, mileage, transmission, fuel type, and price.
- Saves rows to SQLite (`data/used_cars.db`).

### 2) Cleaning
- Removes duplicates and invalid rows.
- Fills missing values with brand-level then global statistics.
- Writes cleaned data back to the same SQLite table.

### 3) Training
- Trains a `CatBoostRegressor` on rows with known prices.
- Applies feature engineering (car age, mileage per year, indicator features).
- Saves outputs:
  - `artifacts/catboost_model.cbm`
  - `artifacts/encoders.joblib`
  - `artifacts/scaler.joblib`
  - `data/usedCars_with_predicted_prices.csv`

### 4) Testing / Inference
- Loads the saved model and preprocessing artifacts.
- Runs predictions on fixed sample vehicles.
- Prints reference outputs to the console.

## Notes

- The repository remains pip-based (no package manager switch).
- `.env.example` is included for optional future configuration; no required environment variables are needed by default.
