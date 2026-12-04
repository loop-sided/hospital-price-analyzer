"""Glue: raw MRF -> parse (streaming) -> standardize -> Parquet.

Parquet rather than CSV for the processed output: it is columnar and typed
(prices stay floats and codes stay strings), compressed (often 10-20x smaller
than the source CSV), and it can be appended chunk by chunk with
``ParquetWriter``. That last point means a 5 GB MRF goes to disk without ever
being held in memory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hpt.parse import DEFAULT_CHUNK_ROWS, MrfFormat, detect_format, iter_mrf_chunks
from hpt.schema import ARROW_SCHEMA, STANDARD_COLUMNS
from hpt.standardize import standardize

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessResult:
    hospital: str
    source: Path
    output: Path
    format: MrfFormat
    rows: int


def process_mrf(
    path: Path,
    hospital: str,
    output: Path,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> ProcessResult:
    """Stream one MRF into a standardized Parquet file, one chunk at a time.

    Writes to ``<output>.part`` and renames it on success, so a crash never
    leaves a truncated file that looks finished.
    """
    path, output = Path(path), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fmt = detect_format(path)
    tmp = output.with_name(output.name + ".part")
    rows = 0
    try:
        with pq.ParquetWriter(tmp, ARROW_SCHEMA, compression="zstd") as writer:
            for i, chunk in enumerate(iter_mrf_chunks(path, chunk_rows), start=1):
                table = standardize(chunk, hospital=hospital, source_file=path.name)
                if table.empty:
                    continue
                writer.write_table(pa.Table.from_pandas(table, schema=ARROW_SCHEMA, preserve_index=False))
                rows += len(table)
                log.info("  %s: chunk %d, %s rows so far", path.name, i, f"{rows:,}")
        tmp.replace(output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log.info("Wrote %s rows -> %s", f"{rows:,}", output)
    return ProcessResult(hospital=hospital, source=path, output=output, format=fmt, rows=rows)


def load_processed(processed_dir: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Load every standardized Parquet file in ``processed_dir`` into one DataFrame.

    Pass ``columns`` to read only what you need: Parquet skips the other
    columns on disk, which matters once the data reaches tens of millions of rows.
    """
    files = sorted(Path(processed_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {processed_dir}; run `hpt process` first")
    tables = [pq.read_table(f, columns=columns) for f in files]
    # Arrow-backed strings keep text in compact Arrow buffers instead of one Python
    # object per value, which cuts memory by roughly 5-10x on tens of millions of rows.
    df = pa.concat_tables(tables).to_pandas(types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get)
    return df[columns or STANDARD_COLUMNS]
