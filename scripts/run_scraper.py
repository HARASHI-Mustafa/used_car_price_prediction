import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from used_car_price_prediction.scraping import run_scraper
from used_car_price_prediction.settings import DEFAULT_BASE_URL


if __name__ == "__main__":
    run_scraper(DEFAULT_BASE_URL)
