# Module 1 - Data Pipeline

## Overview

This module implements an end-to-end data pipeline using the Books to Scrape website.

The pipeline follows:

Scraping -> Cleaning -> Transformation -> SQLite Storage -> SQL Analysis -> Pandas Validation

## Data Collection

The first five catalogue pages of Books to Scrape are scraped, resulting in 100 books.

The extracted fields are:

- Title
- Price
- Star rating
- Availability
- Category

## Data Cleaning

The raw data is transformed into analysis-ready fields:

- \`price_gbp\` - numeric price in GBP
- \`price_inr\` - price converted to INR
- \`rating\` - integer rating from 1 to 5
- \`in_stock\` - Boolean stock status
- \`category\` - book category

The fixed conversion rate used is:

**1 GBP = 105.50 INR**

Numeric parsing failures are handled using median imputation.

## Database Design

The cleaned data is stored in a normalized SQLite database.

### categories table

- \`category_id\` - Primary Key
- \`category_name\` - Unique category name

### books table

- \`book_id\` - Primary Key
- \`title\` - Book title
- \`price_gbp\` - Price in GBP
- \`price_inr\` - Price in INR
- \`rating\` - Rating from 1 to 5
- \`in_stock\` - Availability status
- \`category_id\` - Foreign Key referencing \`categories\`

The \`category_id\` field connects the \`books\` table to the \`categories\` table.

## Repeatable database rebuild

Run the database-loading cell in \`01_data_pipeline.ipynb\` after creating \`df_clean\`.

The cell calls \`rebuild_sqlite_database()\` from \`database_utils.py\`. That function:

1. Validates the required cleaned columns.
2. Starts a SQLite transaction.
3. Drops the previous \`books\` table before the \`categories\` table.
4. Recreates both tables and their primary/foreign-key relationship.
5. Inserts the current cleaned rows and validates the final row counts and foreign keys.

Re-running the cell or the standalone script replaces the prior database contents. It does not append duplicate book rows. The standalone command writes `books.db` next to `clean_books.csv`. The generated database is intentionally not committed, preventing a stale database from being mistaken for the current cleaned dataset.

## SQL Analysis

Six SQL queries are implemented:

1. SELECT + WHERE
2. ORDER BY + LIMIT
3. DISTINCT
4. BETWEEN
5. IN
6. JOIN

The SQL query strings and outputs are saved to \`query_results.txt\` on each run. Queries that use \`LIMIT\` include deterministic tie-breakers.

## Pandas and SQL Validation

The SQL JOIN between \`books\` and \`categories\` is reproduced independently using \`pd.merge()\`.

Both results use the same selected columns and the same ordering: rating descending, then unique \`book_id\` ascending. The notebook uses \`pd.testing.assert_frame_equal()\` to compare values, row order and data types—not merely the number of rows.

## Regression tests

From the repository root, run:

\`\`\`bash
python -m pip install pandas
python -m unittest discover -s data_pipeline -p "test_*.py" -v
\`\`\`

The tests verify that repeated database rebuilds preserve row counts and that SQL JOIN and Pandas MERGE return equivalent results when ratings contain ties.

## Files

\`\`\`text
data_pipeline/
├── 01_data_pipeline.ipynb
├── database_utils.py
├── test_database_utils.py
├── clean_books.csv
├── query_results.txt
└── README.md
\`\`\`
