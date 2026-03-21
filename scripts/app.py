import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from used_car_price_prediction.cli import menu


if __name__ == "__main__":
    menu()
