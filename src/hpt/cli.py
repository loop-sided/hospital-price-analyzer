"""Command-line interface: ``hpt download | process | summarize``.

Each stage reads the previous stage's output from disk, so you can re-run
one stage (say, after changing a parser) without downloading again.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from hpt import config
from hpt.download import download_all, load_hospitals, read_manifest
from hpt.parse import DEFAULT_CHUNK_ROWS
from hpt.pipeline import process_mrf
from hpt.summary import connect, render_summary

log = logging.getLogger("hpt")


def cmd_download(args: argparse.Namespace) -> int:
    hospitals = load_hospitals(args.hospitals)
    results = download_all(hospitals, config.RAW_DIR, config.MANIFEST_PATH, force=args.force)
    for r in results:
        detail = ", ".join(r.files) if r.status == "ok" else r.error
        print(f"[{r.status:5}] {r.hospital}: {detail}")
    return 0 if all(r.status == "ok" for r in results) else 1


def cmd_process(args: argparse.Namespace) -> int:
    if not config.MANIFEST_PATH.exists():
        log.error("No manifest at %s; run `hpt download` first", config.MANIFEST_PATH)
        return 1
    failures = 0
    for record in read_manifest(config.MANIFEST_PATH):
        if record.status != "ok":
            continue
        for rel in record.files:
            source = config.MANIFEST_PATH.parent / rel
            output = config.PROCESSED_DIR / f"{config.slugify(record.hospital)}__{config.slugify(source.stem)}.parquet"
            if output.exists() and output.stat().st_mtime > source.stat().st_mtime and not args.force:
                log.info("Up to date: %s", output.name)
                continue
            try:
                result = process_mrf(source, record.hospital, output, chunk_rows=args.chunk_rows)
                print(f"[ok   ] {record.hospital}: {result.format.value}, {result.rows:,} rows -> {output.name}")
            except Exception as exc:  # report and continue with the other files
                failures += 1
                log.exception("Failed to process %s", source)
                print(f"[error] {record.hospital}: {exc}")
    return 1 if failures else 0


def cmd_summarize(args: argparse.Namespace) -> int:
    print(render_summary(connect(config.PROCESSED_DIR)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hpt", description="Hospital price transparency pipeline")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="find MRFs via cms-hpt.txt and download them")
    p.add_argument("--hospitals", type=Path, default=config.HOSPITALS_CSV)
    p.add_argument("--force", action="store_true", help="re-download even if files exist")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("process", help="parse and standardize downloaded MRFs to Parquet")
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--force", action="store_true", help="re-process even if output is newer")
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("summarize", help="print summary stats and data-quality checks")
    p.set_defaults(func=cmd_summarize)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
