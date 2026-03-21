from pathlib import Path


def test_project_layout_smoke():
    assert Path("src/used_car_price_prediction").exists()
    assert Path("scripts/app.py").exists()


def test_imports_smoke():
    from used_car_price_prediction import cli, cleaning, db_utils, modeling, scraping, settings

    assert callable(cli.menu)
    assert callable(scraping.run_scraper)
    assert callable(cleaning.run_cleaning)
    assert callable(modeling.run_training)
    assert settings.TABLE_NAME == "usedCars"
