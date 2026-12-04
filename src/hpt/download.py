"""Locate and download hospital machine-readable files (MRFs).

Under 45 CFR 180.50 every hospital must post a ``cms-hpt.txt`` file at the
root of its website. It is a plain-text list of blocks like::

    location-name: Dell Seton Medical Center at The University of Texas
    source-page-url: https://healthcare.ascension.org/price-transparency
    mrf-url: https://.../741109643-1093810327_ascension-seton_standardcharges.csv
    contact-name: ...
    contact-email: ...

A health system usually lists all of its hospitals in one file. So for each
row of ``hospitals.csv`` we fetch the domain's ``cms-hpt.txt`` once, match
the hospital to its entry by name, and stream the MRF to disk.

Files are streamed in 1 MiB blocks with a running SHA-256, so multi-GB files
never sit in memory. Results go to a JSON manifest, which the processing
step reads and which records what was downloaded and when.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import logging
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from hpt.config import slugify

log = logging.getLogger(__name__)

# Identify ourselves honestly. We do not disguise the client to get past bot
# protection. Hospitals that block automated access can be handled by
# downloading the file manually and putting its URL in hospitals.csv.
USER_AGENT = "hospital-price-analyzer/0.1 (public price transparency research)"
CHUNK_BYTES = 1 << 20  # 1 MiB
TIMEOUT = (15, 300)  # (connect, read) seconds
MATCH_THRESHOLD = 0.85
PROGRESS_EVERY_BYTES = 100 * CHUNK_BYTES
_ZIP_MAGIC = b"PK\x03\x04"
_DATA_SUFFIXES = {".csv", ".json"}


@dataclass(frozen=True)
class Hospital:
    """One row of ``hospitals.csv``.

    ``location_name`` (optional) pins the exact ``location-name`` in
    cms-hpt.txt when fuzzy matching on ``name`` is ambiguous. ``mrf_url``
    (optional) skips cms-hpt.txt entirely, for sites that block automated
    access or do not publish the file.
    """

    name: str
    website: str
    city: str
    location_name: Optional[str] = None
    mrf_url: Optional[str] = None

    @property
    def slug(self) -> str:
        return slugify(self.name)


@dataclass(frozen=True)
class HptEntry:
    """One location block from a cms-hpt.txt file."""

    location_name: str
    mrf_url: str
    source_page_url: Optional[str] = None


@dataclass
class DownloadResult:
    """Manifest record for one hospital."""

    hospital: str
    city: str
    status: str  # "ok" | "error"
    mrf_url: Optional[str] = None
    files: list[str] = field(default_factory=list)  # paths relative to the manifest
    sha256: Optional[str] = None
    bytes: int = 0
    downloaded_at: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_hospitals(path: Path) -> list[Hospital]:
    """Read ``hospitals.csv`` (required columns: name, website, city)."""

    def optional(row: dict[str, str], key: str) -> Optional[str]:
        value = (row.get(key) or "").strip()
        return value or None

    with Path(path).open(newline="", encoding="utf-8") as f:
        return [
            Hospital(
                name=row["name"].strip(),
                website=row["website"].strip(),
                city=row["city"].strip(),
                location_name=optional(row, "location_name"),
                mrf_url=optional(row, "mrf_url"),
            )
            for row in csv.DictReader(f)
            if (row.get("name") or "").strip()
        ]


# ---------------------------------------------------------------------------
# cms-hpt.txt discovery
# ---------------------------------------------------------------------------


def make_session(retries: int = 4) -> requests.Session:
    """HTTP session with retry and exponential backoff on 429/5xx, honoring Retry-After."""
    retry = Retry(
        total=retries,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def cms_hpt_url(website: str) -> str:
    """cms-hpt.txt always lives at the domain root, whatever page the website points to."""
    parsed = urlparse(website if "://" in website else f"https://{website}")
    return f"{parsed.scheme}://{parsed.netloc}/cms-hpt.txt"


def parse_cms_hpt(text: str) -> list[HptEntry]:
    """Parse cms-hpt.txt into entries.

    Lenient by design: keys are case-insensitive, and a new
    ``location-name`` starts a new block even without a blank line between
    them. Blocks without an ``mrf-url`` are dropped.
    """
    entries: list[HptEntry] = []
    current: dict[str, str] = {}

    def flush() -> None:
        if current.get("location-name") and current.get("mrf-url"):
            entries.append(
                HptEntry(
                    location_name=current["location-name"],
                    mrf_url=current["mrf-url"],
                    source_page_url=current.get("source-page-url"),
                )
            )
        current.clear()

    for raw_line in text.lstrip("﻿").splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        key, sep, value = line.partition(":")  # first colon only; URLs contain colons
        if not sep:
            continue
        key = key.strip().lower()
        if key == "location-name" and "location-name" in current:
            flush()
        current[key] = value.strip()
    flush()
    return entries


def fetch_cms_hpt(website: str, session: requests.Session) -> list[HptEntry]:
    """Download and parse a domain's cms-hpt.txt; raise LookupError if it is missing or empty."""
    url = cms_hpt_url(website)
    resp = session.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    # Without a charset, requests assumes ISO-8859-1 for text/plain, so decode explicitly.
    entries = parse_cms_hpt(resp.content.decode("utf-8-sig", errors="replace"))
    if not entries:
        raise LookupError(f"{url} returned no location entries (got {resp.headers.get('Content-Type')})")
    log.info("Found %d locations in %s", len(entries), url)
    return entries


def _normalize_name(name: str) -> str:
    # "Dell Children's Medical Center (Ascension Seton) " -> "dell children s medical center"
    name = re.sub(r"\(.*?\)", " ", name.lower())
    name = re.sub(r"[^a-z0-9]+", " ", name)
    return " ".join(name.split())


def match_entry(hospital: Hospital, entries: Iterable[HptEntry]) -> HptEntry:
    """Pick the cms-hpt.txt entry for a hospital.

    If ``location_name`` is set it must match exactly (after normalization).
    Otherwise the closest name wins, if it scores at least MATCH_THRESHOLD.
    The threshold is strict on purpose: downloading the wrong hospital's file
    fails silently, while a missed match fails loudly.
    """
    entries = list(entries)
    if hospital.location_name:
        wanted = _normalize_name(hospital.location_name)
        for entry in entries:
            if _normalize_name(entry.location_name) == wanted:
                return entry
        raise LookupError(f"No cms-hpt.txt entry named {hospital.location_name!r}")

    target = _normalize_name(hospital.name)
    scored = sorted(
        ((difflib.SequenceMatcher(None, target, _normalize_name(e.location_name)).ratio(), e) for e in entries),
        key=lambda pair: pair[0],
        reverse=True,
    )
    if scored and scored[0][0] >= MATCH_THRESHOLD:
        score, entry = scored[0]
        log.info("Matched %r -> %r (score %.2f)", hospital.name, entry.location_name, score)
        return entry
    near = ", ".join(f"{e.location_name!r} ({s:.2f})" for s, e in scored[:3])
    raise LookupError(
        f"No confident cms-hpt.txt match for {hospital.name!r}. Closest: {near}. "
        "Set location_name in hospitals.csv to pick one."
    )


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------


def stream_to_file(url: str, dest_dir: Path, session: requests.Session) -> tuple[Path, str, int]:
    """Stream ``url`` into ``dest_dir``; return (path, sha256, bytes).

    The filename comes from the *final* URL after redirects. Writes go to a
    ``.part`` file that is renamed only on success, so an interrupted
    download never looks complete.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    with session.get(url, stream=True, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        name = Path(urlparse(resp.url).path).name or "mrf"
        dest = dest_dir / name
        tmp = dest.with_name(dest.name + ".part")
        expected = int(resp.headers.get("Content-Length") or 0)
        log.info("Downloading %s (%s)", resp.url, f"{expected / 1e6:.0f} MB" if expected else "size unknown")
        try:
            with tmp.open("wb") as f:
                for block in resp.iter_content(CHUNK_BYTES):
                    f.write(block)
                    digest.update(block)
                    total += len(block)
                    if total % PROGRESS_EVERY_BYTES < len(block):
                        log.info("  ... %.0f MB", total / 1e6)
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return dest, digest.hexdigest(), total


def is_zip(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(4) == _ZIP_MAGIC


def extract_data_files(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract the .csv/.json members of a zip.

    Member paths are flattened to their basename, which also blocks
    "zip slip" (members named ``../../something``).
    """
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or Path(name).suffix.lower() not in _DATA_SUFFIXES:
                continue
            target = out_dir / name
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK_BYTES)
            extracted.append(target)
    if not extracted:
        raise ValueError(f"{zip_path.name} contains no .csv or .json files")
    return extracted


def _existing_data_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in _DATA_SUFFIXES)


def download_hospital(
    hospital: Hospital,
    raw_dir: Path,
    session: requests.Session,
    hpt_cache: dict[str, list[HptEntry]],
    force: bool = False,
) -> tuple[str, list[Path], Optional[str], int]:
    """Resolve and download one hospital's MRF; return (mrf_url, data_files, sha256, bytes)."""
    if hospital.mrf_url:
        mrf_url = hospital.mrf_url
    else:
        hpt_url = cms_hpt_url(hospital.website)
        if hpt_url not in hpt_cache:  # one fetch per health-system domain
            hpt_cache[hpt_url] = fetch_cms_hpt(hospital.website, session)
        mrf_url = match_entry(hospital, hpt_cache[hpt_url]).mrf_url

    out_dir = raw_dir / hospital.slug
    cached = _existing_data_files(out_dir)
    if cached and not force:
        log.info("Using cached files for %s (pass --force to re-download)", hospital.name)
        return mrf_url, cached, None, 0

    path, sha256, size = stream_to_file(mrf_url, out_dir, session)
    if is_zip(path):
        files = extract_data_files(path, out_dir)
        path.unlink()  # the extracted files are what we keep; the hash records the original
    else:
        files = [path]
    return mrf_url, files, sha256, size


def download_all(
    hospitals: list[Hospital],
    raw_dir: Path,
    manifest_path: Path,
    force: bool = False,
    session: Optional[requests.Session] = None,
) -> list[DownloadResult]:
    """Download every hospital's MRF and write the manifest.

    One hospital failing (blocked, missing file, bad zip) is recorded and
    does not stop the rest.
    """
    session = session or make_session()
    hpt_cache: dict[str, list[HptEntry]] = {}
    previous = {r.hospital: r for r in read_manifest(manifest_path)} if manifest_path.exists() else {}
    results: list[DownloadResult] = []
    for hospital in hospitals:
        try:
            mrf_url, files, sha256, size = download_hospital(hospital, raw_dir, session, hpt_cache, force)
            result = DownloadResult(
                hospital=hospital.name,
                city=hospital.city,
                status="ok",
                mrf_url=mrf_url,
                files=[str(p.relative_to(manifest_path.parent)) for p in files],
                sha256=sha256,
                bytes=size,
                downloaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            prior = previous.get(hospital.name)
            if sha256 is None and prior is not None and prior.status == "ok":
                # Cached files: keep the provenance from when they were actually downloaded.
                result.sha256, result.bytes, result.downloaded_at = prior.sha256, prior.bytes, prior.downloaded_at
            results.append(result)
        except (requests.RequestException, LookupError, ValueError, zipfile.BadZipFile, OSError) as exc:
            log.error("Failed for %s: %s", hospital.name, exc)
            results.append(DownloadResult(hospital=hospital.name, city=hospital.city, status="error", error=str(exc)))

    manifest_path.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    return results


def read_manifest(manifest_path: Path) -> list[DownloadResult]:
    return [DownloadResult(**record) for record in json.loads(manifest_path.read_text())]
