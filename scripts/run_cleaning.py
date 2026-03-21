import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from used_car_price_prediction.cleaning import run_cleaning


if __name__ == "__main__":
    run_cleaning()
