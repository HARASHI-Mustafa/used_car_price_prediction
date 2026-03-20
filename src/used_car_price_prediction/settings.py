import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DB_NAME = "used_cars.db"
TABLE_NAME = "usedCars"

DB_PATH = DATA_DIR / DB_NAME
PREDICTIONS_CSV_PATH = DATA_DIR / "usedCars_with_predicted_prices.csv"
MODEL_PATH = ARTIFACTS_DIR / "catboost_model.cbm"
ENCODERS_PATH = ARTIFACTS_DIR / "encoders.joblib"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"

DEFAULT_BASE_URL = "https://www.avito.ma/fr/maroc/voitures_d_occasion-%C3%A0_vendre"


def ensure_runtime_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
