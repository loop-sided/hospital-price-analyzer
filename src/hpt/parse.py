"""Streaming parsers for CMS hospital price transparency MRFs.

The CMS template (github.com/CMSgov/hospital-price-transparency) allows three
layouts:

* **CSV tall**: one row per (item, payer, plan), with ``payer_name`` and
  ``plan_name`` columns.
* **CSV wide**: one row per item, plus a column group per payer/plan, e.g.
  ``standard_charge|Aetna|PPO|negotiated_dollar``.
* **JSON**: nested ``standard_charge_information[] -> standard_charges[] ->
  payers_information[]``.

Template CSVs start with two metadata rows (hospital name, version, ...), and
the column header is on row 3.

Every parser yields ``pandas.DataFrame`` chunks in the canonical *tall*
vocabulary (see :class:`hpt.schema.Cms`), so :mod:`hpt.standardize` only has
to understand one shape. Nothing reads a whole file into memory: CSVs are read
``chunk_rows`` at a time and JSON is walked item by item with ijson.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional

import ijson
import pandas as pd

from hpt.schema import Cms

log = logging.getLogger(__name__)

DEFAULT_CHUNK_ROWS = 100_000
CSV_ENCODING = "utf-8-sig"  # strips a byte-order mark if present
HEADER_SEARCH_ROWS = 10
NA_VALUES = ["", "N/A", "n/a", "NA", "null", "NULL", "None", "-"]

# Payer-specific wide columns with 3 parts: <field>|<payer>|<plan>.
# The v2.x template uses estimated_amount and additional_payer_notes. v3.0 adds
# median, percentile, and count columns.
_THREE_PART_PAYER_FIELDS = {
    "estimated_amount",
    "additional_payer_notes",
    "median_amount",
    "10th_percentile",
    "90th_percentile",
    "count",
}

# Wide payer field -> canonical tall column. Fields not listed (notes,
# percentiles) are outside the standardized schema and are dropped.
_PAYER_FIELD_TO_CMS = {
    "negotiated_dollar": Cms.NEG_DOLLAR,
    "negotiated_percentage": Cms.NEG_PCT,
    "negotiated_algorithm": Cms.NEG_ALGO,
    "methodology": Cms.METHODOLOGY,
    "estimated_amount": Cms.ESTIMATED,
}
# A payer/plan only produces a row when at least one of these has a value.
_PAYER_PRICE_COLUMNS = {Cms.NEG_DOLLAR, Cms.NEG_PCT, Cms.NEG_ALGO, Cms.ESTIMATED}


class MrfFormat(str, Enum):
    CSV_TALL = "csv_tall"
    CSV_WIDE = "csv_wide"
    JSON = "json"


class MrfFormatError(ValueError):
    """The file does not look like a CMS-template MRF."""


@dataclass(frozen=True)
class PayerColumn:
    payer: str
    plan: str
    field: str


@dataclass(frozen=True)
class CsvLayout:
    """Where the data starts in a CSV MRF, and what kind it is."""

    format: MrfFormat
    header_row: int  # 0-based row index of the column header
    columns: list[str]
    metadata: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Header handling
# ---------------------------------------------------------------------------


def canonical_column(name: Any) -> str:
    """Normalize a generic header: trim, lowercase, and remove spaces around pipes.

    ``" Standard_Charge | Gross "`` -> ``"standard_charge|gross"``. Do not use
    this on payer-specific wide columns, since it would lowercase the payer
    names (see :func:`parse_payer_column`).
    """
    return "|".join(part.strip().lower() for part in str(name).split("|"))


def parse_payer_column(name: Any) -> Optional[PayerColumn]:
    """Split a wide-format payer column into (payer, plan, field), or return None.

    >>> parse_payer_column("standard_charge|Aetna|PPO|negotiated_dollar")
    PayerColumn(payer='Aetna', plan='PPO', field='negotiated_dollar')
    >>> parse_payer_column("estimated_amount|Aetna|PPO").field
    'estimated_amount'
    >>> parse_payer_column("standard_charge|gross") is None
    True
    """
    parts = [part.strip() for part in str(name).split("|")]
    head = parts[0].lower()
    if len(parts) == 4 and head == "standard_charge":
        return PayerColumn(parts[1], parts[2], parts[3].lower())
    if len(parts) == 3 and head in _THREE_PART_PAYER_FIELDS:
        return PayerColumn(parts[1], parts[2], head)
    return None


def read_csv_layout(path: Path) -> CsvLayout:
    """Find the header row and classify a CSV MRF as tall or wide.

    The template puts the header on row 3, but some files omit the metadata
    rows, so we scan the first few rows for one that contains ``description``.
    """
    with Path(path).open(newline="", encoding=CSV_ENCODING, errors="replace") as f:
        reader = csv.reader(f)
        rows = [row for _, row in zip(range(HEADER_SEARCH_ROWS), reader)]

    for i, row in enumerate(rows):
        canon = {canonical_column(c) for c in row}
        if Cms.DESCRIPTION not in canon:
            continue
        metadata: dict[str, str] = {}
        if i >= 2:  # template: keys on row i-2, values on row i-1
            metadata = {canonical_column(k): v.strip() for k, v in zip(rows[i - 2], rows[i - 1]) if k.strip()}
        if Cms.PAYER in canon:
            fmt = MrfFormat.CSV_TALL
        elif any(parse_payer_column(c) for c in row):
            fmt = MrfFormat.CSV_WIDE
        else:
            # No payer data at all (gross/cash only). The tall path handles it.
            fmt = MrfFormat.CSV_TALL
        return CsvLayout(format=fmt, header_row=i, columns=row, metadata=metadata)

    raise MrfFormatError(f"{Path(path).name}: no header row with a 'description' column in the first {HEADER_SEARCH_ROWS} rows")


def detect_format(path: Path) -> MrfFormat:
    """Classify an MRF by content, not extension (hospitals mislabel files)."""
    with Path(path).open("rb") as f:
        head = f.read(4096).lstrip(b"\xef\xbb\xbf \t\r\n")
    if head[:1] in (b"{", b"["):
        return MrfFormat.JSON
    return read_csv_layout(path).format


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def _read_csv_chunks(path: Path, layout: CsvLayout, chunk_rows: int) -> Iterator[pd.DataFrame]:
    # dtype=str: never let pandas guess. Billing codes like "0350" must keep
    # their leading zero, and prices are cleaned explicitly in standardize.
    return pd.read_csv(
        path,
        skiprows=layout.header_row,
        header=0,
        dtype=str,
        keep_default_na=False,
        na_values=NA_VALUES,
        chunksize=chunk_rows,
        encoding=CSV_ENCODING,
        encoding_errors="replace",
    )


def iter_tall_csv(path: Path, layout: CsvLayout, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> Iterator[pd.DataFrame]:
    """Tall CSV is already in canonical shape; only the headers need normalizing."""
    for chunk in _read_csv_chunks(path, layout, chunk_rows):
        chunk.columns = [canonical_column(c) for c in chunk.columns]
        yield chunk


def melt_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a wide-format chunk to tall: one row per (item, payer, plan) that has a price.

    Items with no payer prices at all are kept as a single row with an empty
    payer, so their gross and cash prices aren't lost. Output rows keep the
    source row order.
    """
    base_cols: list[str] = []
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for col in df.columns:
        payer_col = parse_payer_column(col)
        if payer_col is None:
            base_cols.append(col)
            continue
        target = _PAYER_FIELD_TO_CMS.get(payer_col.field)
        if target is not None:
            groups.setdefault((payer_col.payer, payer_col.plan), {})[col] = target

    base = df[base_cols].rename(columns=canonical_column)
    pieces: list[pd.DataFrame] = []
    has_payer_row = pd.Series(False, index=df.index)

    for (payer, plan), mapping in groups.items():
        values = df[list(mapping)].rename(columns=mapping)
        price_cols = [c for c in values.columns if c in _PAYER_PRICE_COLUMNS]
        mask = values[price_cols].notna().any(axis=1)
        if not mask.any():
            continue
        piece = base.loc[mask].join(values.loc[mask])
        piece[Cms.PAYER] = payer
        piece[Cms.PLAN] = plan
        pieces.append(piece)
        has_payer_row |= mask

    if (~has_payer_row).any():
        pieces.append(base.loc[~has_payer_row])
    if not pieces:
        return base.iloc[0:0]
    return pd.concat(pieces).sort_index(kind="stable").reset_index(drop=True)


def iter_wide_csv(path: Path, layout: CsvLayout, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> Iterator[pd.DataFrame]:
    for chunk in _read_csv_chunks(path, layout, chunk_rows):
        yield melt_wide(chunk)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def _join_list(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return "|".join(str(v) for v in value) or None
    return str(value)


def flatten_json_item(item: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Flatten one ``standard_charge_information`` element into tall records."""
    base: dict[str, Any] = {Cms.DESCRIPTION: item.get("description")}
    for slot, code in enumerate(item.get("code_information") or [], start=1):
        base[Cms.code(slot)] = code.get("code")
        base[Cms.code_type(slot)] = code.get("type")

    for charge in item.get("standard_charges") or []:
        row = {
            **base,
            Cms.SETTING: charge.get("setting"),
            Cms.BILLING_CLASS: charge.get("billing_class"),
            Cms.MODIFIERS: _join_list(charge.get("modifier_code")),
            Cms.GROSS: charge.get("gross_charge"),
            Cms.CASH: charge.get("discounted_cash"),
            Cms.MIN: charge.get("minimum"),
            Cms.MAX: charge.get("maximum"),
        }
        payers = charge.get("payers_information") or []
        if not payers:
            yield row
            continue
        for payer in payers:
            yield {
                **row,
                Cms.PAYER: payer.get("payer_name"),
                Cms.PLAN: payer.get("plan_name"),
                Cms.NEG_DOLLAR: payer.get("standard_charge_dollar"),
                Cms.NEG_PCT: payer.get("standard_charge_percentage"),
                Cms.NEG_ALGO: payer.get("standard_charge_algorithm"),
                Cms.METHODOLOGY: payer.get("methodology"),
                Cms.ESTIMATED: payer.get("estimated_amount"),
            }


def iter_json(path: Path, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> Iterator[pd.DataFrame]:
    """Stream ``standard_charge_information`` items with ijson; peak memory is one chunk."""
    records: list[dict[str, Any]] = []
    with Path(path).open("rb") as f:
        for item in ijson.items(f, "standard_charge_information.item", use_float=True):
            records.extend(flatten_json_item(item))
            if len(records) >= chunk_rows:
                yield pd.DataFrame.from_records(records)
                records = []
    if records:
        yield pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def iter_mrf_chunks(path: Path, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> Iterator[pd.DataFrame]:
    """Detect the format of ``path`` and yield canonical-tall chunks."""
    path = Path(path)
    fmt = detect_format(path)
    log.info("%s: detected %s", path.name, fmt.value)
    if fmt is MrfFormat.JSON:
        yield from iter_json(path, chunk_rows)
        return
    layout = read_csv_layout(path)
    if layout.metadata.get("version"):
        log.info("%s: template version %s", path.name, layout.metadata["version"])
    if fmt is MrfFormat.CSV_WIDE:
        yield from iter_wide_csv(path, layout, chunk_rows)
    else:
        yield from iter_tall_csv(path, layout, chunk_rows)
