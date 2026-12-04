"""Turn canonical-tall chunks into the standardized, typed output table.

Cleaning rules (kept here so every format gets exactly the same treatment):

* **Prices** become floats. ``"$2,500.00"``, ``" 2500 "`` and ``2500`` all
  parse to ``2500.0``. Text that is not a number (``"N/A"``, ``"see contract"``)
  becomes NaN instead of raising an error.
* **Text** is trimmed, internal whitespace is collapsed, and empty strings become nulls.
* **Billing codes**: an item can carry several codes (say a CPT and a
  revenue code). We pick one *primary* code by :data:`CODE_TYPE_PRIORITY`
  so that "find all prices for CPT 70450" is a simple filter. The rest go to
  ``additional_codes`` as ``"RC:0350;CDM:12345"``, so no code is lost.
* ``code_type`` is uppercased. ``setting`` and ``billing_class`` are lowercased.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from hpt.schema import CMS_TO_STANDARD, NUMERIC_COLUMNS, STANDARD_COLUMNS

# Most specific and most comparable across hospitals first. CPT and HCPCS
# are national procedure codes, and DRGs are inpatient case rates. CDM
# (chargemaster) codes are hospital-internal but identify one specific item.
# RC (revenue codes, e.g. 0636 "drugs") are broad billing categories shared by
# thousands of items, so they rank last.
CODE_TYPE_PRIORITY: tuple[str, ...] = (
    "CPT",
    "HCPCS",
    "MS-DRG",
    "APR-DRG",
    "NDC",
    "ICD",
    "APC",
    "EAPG",
    "HIPPS",
    "CDT",
    "R-DRG",
    "S-DRG",
    "APS-DRG",
    "AP-DRG",
    "TRIS-DRG",
    "CMG",
    "CDM",
    "LOCAL",
    "RC",
)
_PRIORITY_RANK = {code_type: rank for rank, code_type in enumerate(CODE_TYPE_PRIORITY)}
_CODE_SLOT = re.compile(r"^code\|(\d+)$")
_NUMBER_JUNK = re.compile(r"[$,%\s]")


def clean_numeric(values: pd.Series) -> pd.Series:
    """Parse money and percentage strings into float64; unparseable values become NaN."""
    text = values.astype(str).str.replace(_NUMBER_JUNK, "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def clean_text(values: pd.Series) -> pd.Series:
    """Trim, collapse whitespace, and turn blank strings into <NA>, as a pandas string dtype."""
    text = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return text.mask(text == "")


def _code_slots(columns: pd.Index) -> list[int]:
    return sorted(int(m.group(1)) for c in columns if (m := _CODE_SLOT.match(str(c))))


def resolve_codes(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (billing_code, code_type, additional_codes) for each row.

    The primary code is the one whose type ranks highest in
    :data:`CODE_TYPE_PRIORITY`. Unknown types rank after known ones, and slot
    order breaks ties.
    """
    index = raw.index
    slots = _code_slots(raw.columns)
    empty = pd.Series(pd.NA, index=index, dtype="string")
    if not slots:
        return empty, empty.copy(), empty.copy()

    def column(name: str) -> pd.Series:
        return clean_text(raw[name]) if name in raw.columns else pd.Series(pd.NA, index=index, dtype="string")

    codes = pd.DataFrame({s: column(f"code|{s}") for s in slots}, index=index)
    types = pd.DataFrame({s: column(f"code|{s}|type").str.upper() for s in slots}, index=index)

    unknown_rank = float(len(CODE_TYPE_PRIORITY))
    rank = types.apply(lambda col: col.map(_PRIORITY_RANK)).astype("float64").fillna(unknown_rank)
    rank = rank.where(codes.notna().to_numpy(), np.inf).to_numpy()

    rows = np.arange(len(index))
    best = rank.argmin(axis=1)
    has_code = np.isfinite(rank[rows, best]) if len(index) else np.zeros(0, dtype=bool)

    code_arr = codes.to_numpy(dtype=object)
    type_arr = types.to_numpy(dtype=object)
    billing_code = pd.Series(np.where(has_code, code_arr[rows, best], None), index=index, dtype="string")
    code_type = pd.Series(np.where(has_code, type_arr[rows, best], None), index=index, dtype="string")

    # copy=True: under pandas 3 copy-on-write, to_numpy() may return a read-only view.
    tagged = (types.fillna("?") + ":" + codes).to_numpy(dtype=object, copy=True)
    tagged[rows, best] = None
    additional = pd.Series(
        [";".join(t for t in row if isinstance(t, str)) for row in tagged],
        index=index,
        dtype="string",
    )
    return billing_code, code_type, additional.mask(additional == "")


def standardize(raw: pd.DataFrame, hospital: str, source_file: str) -> pd.DataFrame:
    """Map one canonical-tall chunk to :data:`hpt.schema.STANDARD_COLUMNS` with clean types."""
    raw = raw.dropna(how="all")
    out = pd.DataFrame(index=raw.index)

    for cms_col, std_col in CMS_TO_STANDARD.items():
        if cms_col in raw.columns:
            source = raw[cms_col]
        else:
            source = pd.Series(pd.NA, index=raw.index, dtype="object")
        out[std_col] = clean_numeric(source) if std_col in NUMERIC_COLUMNS else clean_text(source)

    out["billing_code"], out["code_type"], out["additional_codes"] = resolve_codes(raw)
    out["setting"] = out["setting"].str.lower()
    out["billing_class"] = out["billing_class"].str.lower()
    out["hospital"] = pd.Series(hospital, index=raw.index, dtype="string")
    out["source_file"] = pd.Series(source_file, index=raw.index, dtype="string")
    return out[STANDARD_COLUMNS].reset_index(drop=True)
