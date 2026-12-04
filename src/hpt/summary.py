"""Summary statistics and data-quality checks for the standardized table.

The goal is to make the data's messiness visible before any analysis:
missing prices, percentage-only contracts, inconsistent payer names,
negotiated rates above list price, and so on.

Every statistic is computed in DuckDB, directly on the Parquet files. Three
hospitals already produce about 40M rows, more than pandas can hold on a
laptop. DuckDB streams through the files (spilling to disk if needed), and
only the small result tables become pandas DataFrames.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from hpt.schema import STANDARD_COLUMNS

# Common, comparable outpatient services. Used to spot-check prices across hospitals.
SPOT_CHECK_CODES: dict[str, str] = {
    "99283": "ED visit, moderate (level 3)",
    "99284": "ED visit, high (level 4)",
    "99285": "ED visit, highest (level 5)",
    "70450": "CT head/brain w/o contrast",
    "71046": "Chest X-ray, 2 views",
    "80053": "Comprehensive metabolic panel",
    "85025": "Complete blood count (CBC)",
    "36415": "Routine blood draw",
}
PRICE_COLUMNS = ["negotiated_dollar", "gross_charge", "discounted_cash"]
TABLE = "prices"


def connect(processed_dir: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection with a ``prices`` view over every Parquet file."""
    files = sorted(str(p) for p in Path(processed_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {processed_dir}; run `hpt process` first")
    con = duckdb.connect()
    con.read_parquet(files).create_view(TABLE)
    return con


def total_rows(con: duckdb.DuckDBPyConnection) -> int:
    return con.execute(f"SELECT count(*) FROM {TABLE}").fetchall()[0][0]


def overview(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Row counts and cardinality per hospital."""
    return con.sql(
        f"""
        SELECT hospital,
               count(*)                                                AS rows,
               count(DISTINCT billing_code)                            AS distinct_codes,
               count(DISTINCT payer)                                   AS distinct_payers,
               count(DISTINCT (payer, plan)) FILTER (payer IS NOT NULL) AS payer_plan_pairs,
               round(100 * avg((negotiated_dollar IS NOT NULL)::INT), 1) AS pct_rows_with_dollar_rate
        FROM {TABLE} GROUP BY hospital ORDER BY hospital
        """
    ).df().set_index("hospital")


def null_rates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Percentage of null values for each column, by hospital."""
    columns = [c for c in STANDARD_COLUMNS if c != "hospital"]
    selects = ", ".join(f'round(100 * avg(("{c}" IS NULL)::INT), 1) AS "{c}"' for c in columns)
    return con.sql(f"SELECT hospital, {selects} FROM {TABLE} GROUP BY hospital ORDER BY hospital").df().set_index("hospital").T


def code_type_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    counts = con.sql(
        f"SELECT coalesce(code_type, '<none>') AS code_type, hospital, count(*) AS n FROM {TABLE} GROUP BY ALL"
    ).df()
    table = counts.pivot(index="code_type", columns="hospital", values="n").fillna(0).astype("int64")
    return table.loc[table.sum(axis=1).sort_values(ascending=False).index]


def price_distribution(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Price distributions. Expect heavy right skew: medians matter more than means here."""
    rows = []
    for col in PRICE_COLUMNS:
        stats = con.execute(
            f"""
            SELECT count({col}), avg({col}), min({col}),
                   quantile_cont({col}, [0.01, 0.25, 0.5, 0.75, 0.99]), max({col})
            FROM {TABLE}
            """
        ).fetchall()[0]  # read to the end: DuckDB 2 blocks the connection until a result is fully fetched
        count, mean, low, quantiles, high = stats
        rows.append([col, count, mean, low, *(quantiles or [None] * 5), high])
    columns = ["column", "count", "mean", "min", "1%", "25%", "50%", "75%", "99%", "max"]
    return pd.DataFrame(rows, columns=columns).set_index("column").round(2)


def quality_flags(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Counts of suspicious or hard-to-use rows, by hospital."""
    flags = con.sql(
        f"""
        SELECT hospital,
               count(*) FILTER (billing_code IS NULL)                                  AS no_billing_code,
               count(*) FILTER (payer IS NOT NULL AND negotiated_dollar IS NULL)       AS payer_row_without_dollar_rate,
               count(*) FILTER (negotiated_dollar IS NULL
                                AND (negotiated_percentage IS NOT NULL
                                     OR negotiated_algorithm IS NOT NULL))              AS percent_or_algorithm_only,
               count(*) FILTER (negotiated_dollar <= 0)                                AS negotiated_le_zero,
               count(*) FILTER (negotiated_dollar > gross_charge)                      AS negotiated_above_gross,
               count(*) FILTER (discounted_cash > gross_charge)                        AS cash_above_gross
        FROM {TABLE} GROUP BY hospital ORDER BY hospital
        """
    ).df().set_index("hospital")
    # Extra copies of rows that are identical in every column (GROUP BY treats NULLs as equal).
    duplicates = con.sql(
        f"""
        SELECT hospital, sum(n - 1) AS exact_duplicate_rows
        FROM (SELECT *, count(*) AS n FROM {TABLE} GROUP BY ALL HAVING count(*) > 1)
        GROUP BY hospital
        """
    ).df().set_index("hospital")
    flags["exact_duplicate_rows"] = duplicates["exact_duplicate_rows"].reindex(flags.index).fillna(0).astype("int64")
    return flags.T


def _payer_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def payer_name_variants(con: duckdb.DuckDBPyConnection, top: int = 10) -> pd.DataFrame:
    """Payer names that differ only by case or punctuation, e.g. 'BCBS-TX' and 'bcbs tx'."""
    payers = con.sql(f"SELECT DISTINCT payer FROM {TABLE} WHERE payer IS NOT NULL").df()["payer"]
    if payers.empty:
        return pd.DataFrame()
    grouped = payers.groupby(payers.map(_payer_key)).agg(lambda s: sorted(s))
    result = pd.DataFrame({"variants": grouped.map(len), "spellings": grouped})
    result = result[result["variants"] > 1].sort_values("variants", ascending=False)
    return result.head(top).rename_axis("normalized").reset_index()


def top_payers(con: duckdb.DuckDBPyConnection, top: int = 10) -> pd.DataFrame:
    """Most common payer names, with the number of hospitals that use each spelling."""
    return con.sql(
        f"""
        SELECT payer, count(*) AS rows, count(DISTINCT hospital) AS hospitals, count(DISTINCT plan) AS plans
        FROM {TABLE} WHERE payer IS NOT NULL GROUP BY payer ORDER BY rows DESC LIMIT {int(top)}
        """
    ).df().set_index("payer")


def spot_check_prices(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Negotiated, cash, and gross prices for a handful of common CPT codes, by hospital."""
    codes = list(SPOT_CHECK_CODES)
    table = con.execute(
        f"""
        SELECT billing_code, hospital,
               count(negotiated_dollar)  AS payer_rates,
               min(negotiated_dollar)    AS negotiated_min,
               median(negotiated_dollar) AS negotiated_median,
               max(negotiated_dollar)    AS negotiated_max,
               median(discounted_cash)   AS cash_median,
               median(gross_charge)      AS gross_median
        FROM {TABLE}
        WHERE code_type = 'CPT' AND list_contains(?, billing_code)
        GROUP BY ALL ORDER BY billing_code, hospital
        """,
        [codes],
    ).df()
    if table.empty:
        return table
    table.insert(1, "service", table["billing_code"].map(SPOT_CHECK_CODES))
    return table.set_index(["billing_code", "hospital"]).round(2)


def render_summary(con: duckdb.DuckDBPyConnection) -> str:
    """All sections as one printable report."""
    sections = [
        ("Overview by hospital", overview(con)),
        ("Null rate by column (%)", null_rates(con)),
        ("Primary code types (rows)", code_type_counts(con)),
        ("Price distributions (all hospitals)", price_distribution(con)),
        ("Data quality flags (row counts)", quality_flags(con)),
        ("Top payers", top_payers(con)),
        ("Payer names with multiple spellings", payer_name_variants(con)),
        ("Spot check: common CPT codes", spot_check_prices(con)),
    ]
    out = [f"Total rows: {total_rows(con):,}"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
        for title, table in sections:
            body = table.to_string() if not table.empty else "(none)"
            out.append(f"\n=== {title} ===\n{body}")
    return "\n".join(out)
