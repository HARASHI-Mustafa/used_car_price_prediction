import difflib
import re

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from .db_utils import db_connection
from .settings import TABLE_NAME

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/91.0.4472.124 Safari/537.36"
}


def create_table(conn):
    cursor = conn.cursor()
    cursor.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            brand TEXT,
            model TEXT,
            year INTEGER,
            mileage INTEGER,
            transmission TEXT,
            fuel_type TEXT,
            price REAL,
            UNIQUE(brand, model, year, mileage, transmission, fuel_type)
        )
    """
    )
    conn.commit()


def insert_record(conn, data):
    cursor = conn.cursor()
    cursor.execute(
        f"""
        INSERT OR IGNORE INTO {TABLE_NAME}
        (brand, model, year, mileage, transmission, fuel_type, price)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        data,
    )
    conn.commit()


def export_cleaned_dataset(conn):
    df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", conn)
    df.dropna(subset=["brand", "model", "year"], inplace=True)
    df.drop_duplicates(inplace=True)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["mileage"] = pd.to_numeric(df["mileage"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    columns = ["brand", "model", "year", "mileage", "transmission", "fuel_type", "price"]
    df = df[columns]
    print(f"Total records exported: {len(df)}")
    return df


def get_page(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response
    except requests.exceptions.RequestException as exc:
        print(f"ERROR Failed to access {url} - {exc}")
        return None


def normalize_brand(brand_name):
    valid_brands = [
        "ABARTH", "ACURA", "ALFA ROMEO", "ALPINE", "ASTON MARTIN", "AUDI", "BENTLEY",
        "BMW", "BYD", "CADILLAC", "CHERY", "CHEVROLET", "CHRYSLER", "CITROEN", "CUPRA",
        "DACIA", "DAEWOO", "DAIHATSU", "DFSK", "DODGE", "DS", "FERRARI", "FIAT", "FORD",
        "FOTON", "FUSO", "GAZELLE", "GEELY", "GMC", "GREAT WALL", "HINO", "HONDA", "HUMMER",
        "HYUNDAI", "INFINITI", "ISUZU", "IVECO", "JAGUAR", "JEEP", "KIA", "LANCIA",
        "LAND-ROVER", "LEXUS", "LINCOLN", "MAHINDRA", "MASERATI", "MAZDA", "MAZINO",
        "MERCEDES-BENZ", "MG", "MINI", "MITSUBISHI", "NISSAN", "OPEL", "PEUGEOT", "PORSCHE",
        "RENAULT", "SEAT", "SERES", "SKODA", "SMART", "SSANGYONG", "SUBARU", "SUZUKI",
        "TATA", "TESLA", "TOYOTA", "VOLKSWAGEN", "VOLVO",
    ]

    if not brand_name:
        return None

    brand_upper = brand_name.upper()
    if brand_upper in valid_brands:
        return brand_upper

    closest = difflib.get_close_matches(brand_upper, valid_brands, n=1, cutoff=0.8)
    return closest[0] if closest else brand_upper


def extract_car_data(url):
    page = get_page(url)
    if not page:
        return None

    soup = BeautifulSoup(page.content, "html.parser")
    data = {}

    for div in soup.find_all("div", class_="sc-19cngu6-1 doRGIC"):
        spans = div.find_all("span")
        if len(spans) == 2:
            value, label = spans[0].text.strip(), spans[1].text.strip()
            data[label] = value

    brand = normalize_brand(data.get("Marque"))
    model = data.get("Modèle")
    year = data.get("Année-Modèle")
    mileage = data.get("Kilométrage")
    transmission = data.get("Boite de vitesses")
    fuel_type = data.get("Type de carburant")

    year = int(re.sub(r"\D", "", year)) if year else None
    mileage = int(re.findall(r"\d[\d ]*", mileage)[-1].replace(" ", "")) if mileage else None

    return brand, model, year, mileage, transmission, fuel_type


def run_scraper(base_url):
    with db_connection() as conn:
        create_table(conn)
        total_cars = 0
        page_number = 1
        max_cars = 10

        print("\nStarting Scraping...")

        while total_cars < max_cars:
            url = f"{base_url}?o={page_number}"
            response = get_page(url)
            if not response:
                break

            soup = BeautifulSoup(response.content, "lxml")
            car_links = soup.find_all("a", href=lambda href: href and "/voitures_d_occasion/" in href)
            if not car_links:
                print("No more listings found. Scraping complete.")
                break

            for car_element in tqdm(car_links, desc=f"Page {page_number}", ncols=80):
                if total_cars >= max_cars:
                    print(f"Reached limit ({total_cars} cars).")
                    break

                price_tag = car_element.find("span", class_="sc-b88r7z-2 eVweKh")
                if price_tag:
                    raw_price = price_tag.text.strip()
                    price = float(re.sub(r"[^0-9]", "", raw_price)) if raw_price else None
                else:
                    price = None

                car_data = extract_car_data(car_element["href"])
                if not car_data:
                    continue

                brand, model, year, mileage, transmission, fuel_type = car_data
                insert_record(conn, (brand, model, year, mileage, transmission, fuel_type, price))
                total_cars += 1

            page_number += 1

        print(f"\nScraping completed successfully. Total cars saved: {total_cars}")
        cleaned_df = export_cleaned_dataset(conn)
        print(cleaned_df.head())
