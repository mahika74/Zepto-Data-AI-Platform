"""Reusable, idempotent SQLite loading utilities for the Zepto data pipeline."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = (
    "title",
    "price_gbp",
    "price_inr",
    "rating",
    "in_stock",
    "category",
)


def rebuild_sqlite_database(
    cleaned_books: pd.DataFrame,
    database_path: str | Path = "books.db",
) -> dict[str, int]:
    """Replace SQLite tables from the current cleaned DataFrame.

    This operation is transactional and idempotent: running it repeatedly with
    the same input produces the same row counts rather than appending duplicates.
    """
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in cleaned_books.columns
    ]
    if missing_columns:
        raise ValueError(f"Cleaned dataset is missing required columns: {missing_columns}")
    if cleaned_books.empty:
        raise ValueError("Refusing to rebuild the database from an empty cleaned dataset.")

    frame = cleaned_books.loc[:, REQUIRED_COLUMNS].copy()
    if frame.isna().any().any():
        null_columns = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Required database fields contain missing values: {null_columns}")

    frame["title"] = frame["title"].astype(str)
    frame["category"] = frame["category"].astype(str)
    frame["price_gbp"] = pd.to_numeric(frame["price_gbp"], errors="raise").astype(float)
    frame["price_inr"] = pd.to_numeric(frame["price_inr"], errors="raise").astype(float)
    frame["rating"] = pd.to_numeric(frame["rating"], errors="raise").astype(int)
    frame["in_stock"] = frame["in_stock"].map(lambda value: int(bool(value)))

    if not frame["rating"].between(1, 5).all():
        raise ValueError("Book ratings must be integers from 1 through 5.")
    if (frame[["price_gbp", "price_inr"]] < 0).any().any():
        raise ValueError("Book prices cannot be negative.")

    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")

        # Drop the child table before its parent while FK enforcement is enabled.
        connection.execute("DROP TABLE IF EXISTS books")
        connection.execute("DROP TABLE IF EXISTS categories")

        connection.execute(
            """CREATE TABLE categories (
                category_id INTEGER PRIMARY KEY AUTOINCREMENT,
                category_name TEXT UNIQUE NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE books (
                book_id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                price_gbp REAL,
                price_inr REAL,
                rating INTEGER,
                in_stock INTEGER,
                category_id INTEGER NOT NULL,
                FOREIGN KEY (category_id) REFERENCES categories(category_id)
            )"""
        )

        category_names = sorted(frame["category"].unique().tolist())
        connection.executemany(
            "INSERT INTO categories (category_name) VALUES (?)",
            [(name,) for name in category_names],
        )
        category_ids = dict(
            connection.execute(
                "SELECT category_name, category_id FROM categories"
            ).fetchall()
        )

        rows: list[tuple[Any, ...]] = []
        for row in frame.itertuples(index=False, name=None):
            title, price_gbp, price_inr, rating, in_stock, category = row
            rows.append(
                (title, price_gbp, price_inr, rating, in_stock, category_ids[category])
            )

        connection.executemany(
            """INSERT INTO books
               (title, price_gbp, price_inr, rating, in_stock, category_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            rows,
        )

        book_count = connection.execute(
            "SELECT COUNT(*) FROM books"
        ).fetchone()[0]
        category_count = connection.execute(
            "SELECT COUNT(*) FROM categories"
        ).fetchone()[0]
        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if book_count != len(frame):
            raise RuntimeError(
                f"Database row-count mismatch: expected {len(frame)}, found {book_count}."
            )
        if category_count != len(category_names):
            raise RuntimeError(
                "Database category count does not match the cleaned dataset."
            )
        if foreign_key_errors:
            raise RuntimeError(
                f"SQLite foreign-key validation failed: {foreign_key_errors}"
            )

        connection.commit()
        return {"books": int(book_count), "categories": int(category_count)}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent
    csv_path = data_dir / "clean_books.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Expected cleaned dataset at {csv_path}. Run the cleaning notebook first."
        )

    cleaned = pd.read_csv(csv_path)
    stats = rebuild_sqlite_database(cleaned, data_dir / "books.db")
    print("SQLite database rebuilt successfully.")
    print(f"Books: {stats['books']}")
    print(f"Categories: {stats['categories']}")
