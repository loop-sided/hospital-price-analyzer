"""Downloader tests that need no network: cms-hpt.txt parsing, matching, and zip handling."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from hpt.download import Hospital, cms_hpt_url, extract_data_files, is_zip, match_entry, parse_cms_hpt

# Modeled on a real system-wide file: stray whitespace, parenthetical suffixes,
# and no blank line between the last two blocks.
CMS_HPT = """﻿location-name: Dell Seton Medical Center at The University of Texas (Ascension Seton)
source-page-url: https://example.org/price-transparency
mrf-url: https://example.org/files/dell-seton.csv
contact-name: Jane Doe

location-name:  Dell Children's Medical Center (Ascension Seton)
mrf-url: https://example.org/files/dell-childrens.csv
location-name: Ascension Seton Medical Center Austin (Ascension Seton)
MRF-URL: https://example.org/files/seton-austin.csv
"""


def hospital(name: str, location_name: str | None = None) -> Hospital:
    return Hospital(name=name, website="https://example.org/some/page", city="Austin", location_name=location_name)


def test_cms_hpt_url_uses_domain_root() -> None:
    assert cms_hpt_url("https://example.org/locations/tx/austin") == "https://example.org/cms-hpt.txt"
    assert cms_hpt_url("example.org") == "https://example.org/cms-hpt.txt"


def test_parse_cms_hpt() -> None:
    entries = parse_cms_hpt(CMS_HPT)
    assert [e.mrf_url.rsplit("/", 1)[1] for e in entries] == ["dell-seton.csv", "dell-childrens.csv", "seton-austin.csv"]
    assert entries[0].source_page_url == "https://example.org/price-transparency"


@pytest.mark.parametrize(
    "name,expected_file",
    [
        ("Dell Children's Medical Center", "dell-childrens.csv"),
        ("Dell Seton Medical Center at the University of Texas", "dell-seton.csv"),
    ],
)
def test_match_entry_fuzzy(name: str, expected_file: str) -> None:
    assert match_entry(hospital(name), parse_cms_hpt(CMS_HPT)).mrf_url.endswith(expected_file)


def test_match_entry_rejects_weak_match() -> None:
    with pytest.raises(LookupError, match="No confident"):
        match_entry(hospital("St. David's Medical Center"), parse_cms_hpt(CMS_HPT))


def test_match_entry_explicit_location_name() -> None:
    h = hospital("Seton Austin", location_name="Ascension Seton Medical Center Austin")
    assert match_entry(h, parse_cms_hpt(CMS_HPT)).mrf_url.endswith("seton-austin.csv")


def test_extract_zip_keeps_data_files_and_blocks_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "mrf.csv"  # misleading extension, like the real Ascension files
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/dir/charges.csv", "description\nx\n")
        zf.writestr("../../evil.json", "{}")
        zf.writestr("readme.txt", "ignore me")
    assert is_zip(archive)

    out = tmp_path / "out"
    out.mkdir()
    files = extract_data_files(archive, out)
    assert sorted(p.name for p in files) == ["charges.csv", "evil.json"]
    assert all(p.parent == out for p in files)
