import sqlite3

from .cleaning import run_cleaning
from .db_utils import db_connection
from .modeling import run_reference_predictions, run_training
from .scraping import run_scraper
from .settings import DB_PATH, DEFAULT_BASE_URL, TABLE_NAME


def menu():
    is_dataset_ready = False
    if DB_PATH.is_file():
        try:
            with db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                row_count = cursor.fetchone()[0]
            if row_count >= 10:
                is_dataset_ready = True
            else:
                print(f"Database exists but table '{TABLE_NAME}' has less than 10 rows ({row_count}).")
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

            raw_choice = input("Select an option (1-5): ").strip()
            if not raw_choice.isdigit():
                print("Invalid input. Please enter a number between 1 and 5.")
                continue

            choice = int(raw_choice)

            if choice == 1:
                run_scraper(DEFAULT_BASE_URL)
                is_dataset_ready = True
            elif choice == 2:
                if not is_dataset_ready:
                    print("The database does not exist. Please create it first.")
                else:
                    run_cleaning()
            elif choice == 3:
                if not is_dataset_ready:
                    print("The database does not exist. Please create it first.")
                else:
                    run_training()
            elif choice == 4:
                if not is_dataset_ready:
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
