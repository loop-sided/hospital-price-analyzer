"""Summary queries run in DuckDB over Parquet; check them on the fixture data."""

from __future__ import annotations

from pathlib import Path

import pytest

from hpt.pipeline import process_mrf
from hpt.summary import connect, overview, quality_flags, render_summary, spot_check_prices


@pytest.fixture
def con(tmp_path: Path, fixtures_dir: Path):
    process_mrf(fixtures_dir / "tall.csv", "Test General Hospital", tmp_path / "a.parquet")
    process_mrf(fixtures_dir / "sample.json", "Other Hospital", tmp_path / "b.parquet")
    return connect(tmp_path)


def test_overview_counts(con) -> None:
    table = overview(con)
    assert table.loc["Test General Hospital", "rows"] == 3
    assert table.loc["Test General Hospital", "payer_plan_pairs"] == 2


def test_quality_flags(con) -> None:
    flags = quality_flags(con)["Test General Hospital"]
    assert flags["percent_or_algorithm_only"] == 1  # BCBS percentage-only contract
    assert flags["exact_duplicate_rows"] == 0


def test_spot_check_includes_ct_and_ed(con) -> None:
    table = spot_check_prices(con)
    assert {"70450", "99285"} <= set(table.index.get_level_values("billing_code"))


def test_render_summary_runs(con) -> None:
    assert "Total rows: 6" in render_summary(con)
