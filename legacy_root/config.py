import warnings
import sqlite3

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore")

# DATABASE SETTINGS
DB_NAME = "used_cars.db"
TABLE_NAME = "usedCars"

def create_db_connection():
    return sqlite3.connect(DB_NAME)
