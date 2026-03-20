import os
import sqlite3

from .cleaning import run_cleaning
from .db_utils import db_connection
from .modeling import run_reference_predictions, run_training
from .scraping import run_scraper
from .settings import DB_PATH, DEFAULT_BASE_URL, TABLE_NAME


def menu():
    database_created = False
    if os.path.isfile(DB_PATH):
        try:
            with db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                count = cursor.fetchone()[0]
            if count >= 10:
                database_created = True
            else:
                print(f"Database exists but table '{TABLE_NAME}' has less than 10 rows ({count}).")
        except sqlite3.OperationalError:
            print(f"Table '{TABLE_NAME}' does not exist. Please create the dataset first.")
    else:
        print(f"Database file '{DB_PATH.name}' does not exist. Please create the dataset first.")

    try:
        while True:
            print()
            print("1. Create the dataset")
            print("2. Filter the dataset")
            print("3. Predict missing prices")
            print("4. Test the model")
            print("5. Exit")
            print()

            choice = int(input("Select an option (1-5): "))

            if choice == 1:
                run_scraper(DEFAULT_BASE_URL)
                database_created = True
            elif choice == 2:
                if not database_created:
                    print("The database does not exist. Please create it first.")
                else:
                    run_cleaning()
            elif choice == 3:
                if not database_created:
                    print("The database does not exist. Please create it first.")
                else:
                    run_training()
            elif choice == 4:
                if not database_created:
                    print("The database does not exist. Please create it first.")
                else:
                    run_reference_predictions()
            elif choice == 5:
                print("Goodbye!")
                break
            else:
                print("Invalid option. Please select a valid one.")
    except KeyboardInterrupt:
        print()
        print("Program manually interrupted. Goodbye!")
