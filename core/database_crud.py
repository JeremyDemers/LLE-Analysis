"""SQLite persistence for analyzed experiments."""

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    exp_number TEXT NOT NULL,
    plate_position TEXT NOT NULL,
    vol_1 REAL NOT NULL,
    vol_2 REAL NOT NULL,
    date TIMESTAMP NOT NULL
)
"""


def database_path() -> Path:
    configured = Path(os.getenv("DATABASE_PATH", "database/lle.db")).expanduser()
    path = configured if configured.is_absolute() else PROJECT_ROOT / configured
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def initialize_database() -> Path:
    path = database_path()
    with sqlite3.connect(path) as connection:
        connection.execute(SCHEMA)
    return path


def file_data(data, experiment):
    """Atomically replace an experiment's saved analysis rows."""
    path = initialize_database()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "DELETE FROM experiments WHERE exp_number = ?", (experiment,)
        )
        connection.executemany(
            """
            INSERT INTO experiments (exp_number, plate_position, vol_1, vol_2, date)
            VALUES (?, ?, ?, ?, ?)
            """,
            data,
        )


def retrieve_experiment(exp_number):
    path = initialize_database()
    with sqlite3.connect(path) as connection:
        return connection.execute(
            "SELECT * FROM experiments WHERE exp_number = ?",
            (exp_number,),
        ).fetchall()


def delete_experiment(exp_number):
    path = initialize_database()
    with sqlite3.connect(path) as connection:
        cursor = connection.execute(
            "DELETE FROM experiments WHERE exp_number = ?",
            (exp_number,),
        )
    return cursor.rowcount
