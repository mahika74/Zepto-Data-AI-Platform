"""Regression tests for the Zepto SQLite rebuild and join comparison."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

try:
    from .database_utils import rebuild_sqlite_database
except ImportError:
    from database_utils import rebuild_sqlite_database


class DatabasePipelineRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "books.db"
        # Multiple equal ratings intentionally exercise deterministic tie-breaking.
        self.cleaned_books = pd.DataFrame(
            [
                ("The Amber Book", 10.0, 1055.0, 5, True, "Fiction"),
                ("A Quiet River", 11.0, 1160.5, 5, True, "Poetry"),
                ("A Quiet River 2", 12.0, 1266.0, 5, False, "Poetry"),
                ("Blue Horizon", 13.0, 1371.5, 4, True, "Fiction"),
                ("Cedar Road", 14.0, 1477.0, 4, False, "History"),
                ("Distant Stars", 15.0, 1582.5, 4, True, "History"),
                ("Eternal Spring", 16.0, 1688.0, 3, True, "Fiction"),
                ("Falling Leaves", 17.0, 1793.5, 3, True, "Poetry"),
                ("Golden Hours", 18.0, 1899.0, 3, False, "History"),
                ("Hidden Paths", 19.0, 2004.5, 2, True, "Fiction"),
                ("Island Tales", 20.0, 2110.0, 2, False, "Poetry"),
                ("Juniper Lane", 21.0, 2215.5, 1, True, "History"),
            ],
            columns=[
                "title", "price_gbp", "price_inr", "rating", "in_stock", "category"
            ],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_database_rebuild_is_idempotent(self) -> None:
        first = rebuild_sqlite_database(self.cleaned_books, self.database_path)
        second = rebuild_sqlite_database(self.cleaned_books, self.database_path)

        self.assertEqual(first, {"books": 12, "categories": 3})
        self.assertEqual(second, first)
        with sqlite3.connect(self.database_path) as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM books").fetchone()[0], 12
            )
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM categories").fetchone()[0], 3
            )
            self.assertEqual(
                connection.execute("PRAGMA foreign_key_check").fetchall(), []
            )

    def test_sql_join_matches_pandas_merge_with_rating_ties(self) -> None:
        rebuild_sqlite_database(self.cleaned_books, self.database_path)
        columns = [
            "book_id", "title", "price_gbp", "rating", "in_stock", "category_name"
        ]

        with sqlite3.connect(self.database_path) as connection:
            books_db = pd.read_sql_query("SELECT * FROM books", connection)
            categories_db = pd.read_sql_query("SELECT * FROM categories", connection)
            sql_result = pd.read_sql_query(
                """SELECT b.book_id, b.title, b.price_gbp, b.rating, b.in_stock,
                          c.category_name
                   FROM books AS b
                   INNER JOIN categories AS c ON b.category_id = c.category_id
                   ORDER BY b.rating DESC, b.book_id ASC
                   LIMIT 10""",
                connection,
            )

        pandas_result = (
            books_db.merge(categories_db, on="category_id", how="inner")
            .sort_values(
                by=["rating", "book_id"],
                ascending=[False, True],
                kind="mergesort",
            )
            .loc[:, columns]
            .head(10)
            .reset_index(drop=True)
        )
        sql_result = sql_result.loc[:, columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(sql_result, pandas_result, check_dtype=True)


    def test_repository_csv_rebuild_and_join_equivalence(self) -> None:
        csv_path = Path(__file__).with_name("clean_books.csv")
        if not csv_path.is_file():
            self.skipTest("Repository clean_books.csv is not available.")

        real_cleaned_data = pd.read_csv(csv_path)
        stats = rebuild_sqlite_database(real_cleaned_data, self.database_path)
        self.assertEqual(stats["books"], len(real_cleaned_data))

        selected_columns = [
            "book_id", "title", "price_gbp", "rating", "in_stock", "category_name"
        ]
        with sqlite3.connect(self.database_path) as connection:
            sql_result = pd.read_sql_query(
                """SELECT b.book_id, b.title, b.price_gbp, b.rating, b.in_stock,
                          c.category_name
                   FROM books AS b
                   INNER JOIN categories AS c ON b.category_id = c.category_id
                   ORDER BY b.rating DESC, b.book_id ASC
                   LIMIT 10""",
                connection,
            )
            books_db = pd.read_sql_query("SELECT * FROM books", connection)
            categories_db = pd.read_sql_query("SELECT * FROM categories", connection)

        pandas_result = (
            books_db.merge(categories_db, on="category_id", how="inner")
            .sort_values(
                by=["rating", "book_id"],
                ascending=[False, True],
                kind="mergesort",
            )
            .loc[:, selected_columns]
            .head(10)
            .reset_index(drop=True)
        )
        sql_result = sql_result.loc[:, selected_columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(sql_result, pandas_result, check_dtype=True)


if __name__ == "__main__":
    unittest.main()
