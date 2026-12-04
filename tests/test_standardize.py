from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hpt.standardize import clean_numeric, clean_text, resolve_codes


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("$1,234.50", 1234.5),
        (" 2500 ", 2500.0),
        ("45%", 45.0),
        (900.5, 900.5),
        ("N/A", np.nan),
        ("see contract", np.nan),
        (None, np.nan),
    ],
)
def test_clean_numeric(raw: object, expected: float) -> None:
    result = clean_numeric(pd.Series([raw], dtype=object))
    assert result.dtype == "float64"
    np.testing.assert_equal(result.iloc[0], expected)


def test_clean_text_collapses_whitespace_and_blanks() -> None:
    result = clean_text(pd.Series(["  Blue  Cross\tTX ", "   ", None]))
    assert result.iloc[0] == "Blue Cross TX"
    assert result.iloc[1:].isna().all()


def test_resolve_codes_prefers_cpt_over_revenue_code() -> None:
    raw = pd.DataFrame(
        {
            "code|1": ["0450", "12345", None],
            "code|1|type": ["rc", "CDM", None],
            "code|2": ["99285", "J1885", None],
            "code|2|type": ["CPT", "hcpcs", None],
        }
    )
    code, code_type, extra = resolve_codes(raw)
    assert code.tolist()[:2] == ["99285", "J1885"]
    assert code_type.tolist()[:2] == ["CPT", "HCPCS"]
    assert extra.tolist()[:2] == ["RC:0450", "CDM:12345"]
    assert code.isna().iloc[2] and extra.isna().iloc[2]


def test_resolve_codes_prefers_chargemaster_over_revenue_code() -> None:
    """Real Ascension files pair a CDM item code with a broad revenue code (e.g. 636 = drugs)."""
    raw = pd.DataFrame({"code|1": ["10000076"], "code|1|type": ["CDM"], "code|2": ["636"], "code|2|type": ["RC"]})
    code, code_type, extra = resolve_codes(raw)
    assert (code.iloc[0], code_type.iloc[0], extra.iloc[0]) == ("10000076", "CDM", "RC:636")
