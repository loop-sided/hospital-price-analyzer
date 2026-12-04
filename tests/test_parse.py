"""Parser tests.

The core property: the same data published as tall CSV, wide CSV, or JSON
must produce the same standardized table. The fixtures encode two items:

* A CT scan with two codes (RC listed first, then CPT), an Aetna dollar
  rate, and a BCBS percentage-only rate.
* An ED visit with only gross and cash prices and no payer data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from hpt.parse import (
    MrfFormat,
    canonical_column,
    detect_format,
    iter_mrf_chunks,
    melt_wide,
    parse_payer_column,
    read_csv_layout,
)
from hpt.pipeline import load_processed, process_mrf
from hpt.schema import STANDARD_COLUMNS
from hpt.standardize import standardize

HOSPITAL = "Test General Hospital"
FORMATS = [("tall.csv", MrfFormat.CSV_TALL), ("wide.csv", MrfFormat.CSV_WIDE), ("sample.json", MrfFormat.JSON)]

EXPECTED = pd.DataFrame(
    {
        "billing_code": ["70450", "70450", "99285"],
        "code_type": ["CPT", "CPT", "CPT"],
        "description": ["CT HEAD W/O CONTRAST", "CT HEAD W/O CONTRAST", "ED VISIT LEVEL 5"],
        "setting": ["outpatient", "outpatient", "both"],
        "payer": ["Aetna", "BCBS Texas", None],
        "plan": ["PPO", "HMO", None],
        "negotiated_dollar": [900.50, np.nan, np.nan],
        "gross_charge": [2500.0, 2500.0, 3000.0],
        "discounted_cash": [1250.0, 1250.0, 1500.0],
        "negotiated_percentage": [np.nan, 45.0, np.nan],
        "estimated_amount": [np.nan, 1125.0, np.nan],
        "min_charge": [900.50, 900.50, np.nan],
        "max_charge": [1125.0, 1125.0, np.nan],
        "methodology": ["fee schedule", "percent of total billed charges", None],
        "additional_codes": ["RC:0350", "RC:0350", None],
    }
)


def parse_fixture(path: Path, chunk_rows: int = 100_000) -> pd.DataFrame:
    chunks = [standardize(c, HOSPITAL, path.name) for c in iter_mrf_chunks(path, chunk_rows)]
    return pd.concat(chunks, ignore_index=True)


def comparable(df: pd.DataFrame) -> pd.DataFrame:
    """Expected columns only, sorted, with plain dtypes, so formats can be compared."""
    out = df[list(EXPECTED.columns)].astype(object).where(df[list(EXPECTED.columns)].notna(), None)
    out = out.sort_values(["description", "payer"], na_position="last").reset_index(drop=True)
    for col in EXPECTED.select_dtypes("number").columns:
        out[col] = out[col].astype("float64")
    return out


@pytest.mark.parametrize("filename,expected_format", FORMATS)
def test_detect_format(fixtures_dir: Path, filename: str, expected_format: MrfFormat) -> None:
    assert detect_format(fixtures_dir / filename) is expected_format


@pytest.mark.parametrize("filename", [f for f, _ in FORMATS])
def test_all_formats_standardize_identically(fixtures_dir: Path, filename: str) -> None:
    result = parse_fixture(fixtures_dir / filename)
    assert list(result.columns) == STANDARD_COLUMNS
    assert (result["hospital"] == HOSPITAL).all()
    pdt.assert_frame_equal(comparable(result), comparable(EXPECTED))


@pytest.mark.parametrize("filename", [f for f, _ in FORMATS])
def test_chunk_size_does_not_change_output(fixtures_dir: Path, filename: str) -> None:
    path = fixtures_dir / filename
    pdt.assert_frame_equal(comparable(parse_fixture(path, chunk_rows=1)), comparable(parse_fixture(path)))


def test_csv_layout_reads_metadata_rows(fixtures_dir: Path) -> None:
    layout = read_csv_layout(fixtures_dir / "tall.csv")
    assert layout.header_row == 2
    assert layout.metadata["hospital_name"] == HOSPITAL
    assert layout.metadata["version"] == "2.2.0"


def test_csv_without_metadata_rows(tmp_path: Path, fixtures_dir: Path) -> None:
    """Some hospitals skip the two template metadata rows. Header on row 1 must still parse."""
    lines = (fixtures_dir / "tall.csv").read_text().splitlines()
    path = tmp_path / "no_meta.csv"
    path.write_text("\n".join(lines[2:]) + "\n")
    assert read_csv_layout(path).header_row == 0
    pdt.assert_frame_equal(comparable(parse_fixture(path)), comparable(EXPECTED))


def test_billing_codes_keep_leading_zeros(fixtures_dir: Path) -> None:
    result = parse_fixture(fixtures_dir / "tall.csv")
    assert "RC:0350" in set(result["additional_codes"].dropna())


def test_canonical_column_normalizes_spacing_and_case() -> None:
    assert canonical_column(" Standard_Charge | Gross ") == "standard_charge|gross"


def test_parse_payer_column_preserves_payer_case() -> None:
    col = parse_payer_column("standard_charge| BCBS Texas |HMO|Negotiated_Dollar")
    assert col is not None
    assert (col.payer, col.plan, col.field) == ("BCBS Texas", "HMO", "negotiated_dollar")
    assert parse_payer_column("code|1|type") is None
    assert parse_payer_column("standard_charge|gross") is None


def test_melt_wide_skips_payers_with_no_price() -> None:
    wide = pd.DataFrame(
        {
            "description": ["MRI"],
            "standard_charge|gross": ["800"],
            "standard_charge|Aetna|PPO|negotiated_dollar": ["400"],
            "standard_charge|Cigna|EPO|negotiated_dollar": [None],
            "standard_charge|Cigna|EPO|methodology": ["fee schedule"],  # methodology alone is not a price
        }
    )
    tall = melt_wide(wide)
    assert tall["payer_name"].tolist() == ["Aetna"]
    assert tall["standard_charge|gross"].tolist() == ["800"]


def test_pipeline_round_trips_through_parquet(tmp_path: Path, fixtures_dir: Path) -> None:
    result = process_mrf(fixtures_dir / "wide.csv", HOSPITAL, tmp_path / "test.parquet")
    assert result.rows == 3 and result.format is MrfFormat.CSV_WIDE
    assert not list(tmp_path.glob("*.part"))
    loaded = load_processed(tmp_path)
    assert list(loaded.columns) == STANDARD_COLUMNS
    pdt.assert_frame_equal(comparable(loaded), comparable(EXPECTED))
