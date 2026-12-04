# Hospital Price Analyzer

[![tests](https://github.com/loop-sided/hospital-price-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/loop-sided/hospital-price-analyzer/actions/workflows/tests.yml)

How much do Texas hospitals actually charge, and how much does the price for the
same service vary by hospital and by insurer?

Since 2021, federal rules ([45 CFR 180](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-E/part-180))
require every US hospital to publish a machine-readable file (MRF) of its
standard charges, including the rates negotiated with each insurer. The data is
public but hard to use: files run to several GB each, come in three different
layouts, and vary in quality. This project builds a pipeline that turns them
into one clean, comparable table.

## Pipeline

```
hospitals.csv ──► download ──► data/raw/<hospital>/*.csv|json ──► process ──► data/processed/*.parquet ──► summarize / notebooks
                  │                                                │
                  cms-hpt.txt discovery                            parse (streaming) → standardize
```

| Stage | Module | What it does |
|---|---|---|
| `hpt download` | `src/hpt/download.py` | Reads `data/hospitals.csv` and fetches each hospital's `/cms-hpt.txt` (the federally required index file). Matches the hospital to its entry, streams the MRF to disk, unzips it if needed, and records URL, SHA-256, and timestamp in `data/manifest.json`. |
| `hpt process` | `src/hpt/parse.py`, `src/hpt/standardize.py`, `src/hpt/pipeline.py` | Detects the format (tall CSV, wide CSV, or JSON), streams it in chunks, maps it to one standardized schema, and appends each chunk to a Parquet file. |
| `hpt summarize` | `src/hpt/summary.py` | Runs SQL in DuckDB directly on the Parquet files and prints row counts, null rates, code types, price distributions, data-quality flags, and a cross-hospital price spot check. |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

hpt download     # ~700 MB zipped -> ~11 GB of CSV for the 3 starter hospitals
hpt process      # streams each file to Parquet
hpt summarize
pytest           # 37 tests, no network needed
```

To add hospitals, add rows to `data/hospitals.csv`:

| column | required | notes |
|---|---|---|
| `name`, `website`, `city` | yes | `cms-hpt.txt` is looked up at the root of `website`'s domain |
| `location_name` | no | exact `location-name` from cms-hpt.txt, if fuzzy name matching is ambiguous |
| `mrf_url` | no | skip discovery and download this URL directly |

## Standardized schema

One row per (item, setting, payer, plan). Items with no payer-specific rates
get one row with an empty `payer`, so their gross and cash prices are kept.

| column | type | meaning |
|---|---|---|
| `hospital` | str | hospital name from `hospitals.csv` |
| `billing_code`, `code_type` | str | primary code, chosen by priority CPT > HCPCS > MS-DRG > … > CDM > RC |
| `description` | str | hospital's description of the item or service |
| `setting`, `billing_class` | str | inpatient / outpatient / both; facility / professional |
| `payer`, `plan` | str | insurer and plan, as the hospital spells them |
| `negotiated_dollar` | float | payer-specific negotiated rate in $ |
| `gross_charge` | float | list ("chargemaster") price |
| `discounted_cash` | float | self-pay price |
| `negotiated_percentage`, `negotiated_algorithm` | float, str | for contracts that are not a flat dollar amount |
| `estimated_amount` | float | hospital's estimate of the allowed amount for percent/algorithm contracts (v2 template) |
| `min_charge`, `max_charge` | float | de-identified min/max negotiated rate across payers |
| `methodology`, `modifiers` | str | contract type (fee schedule, case rate, …); billing modifiers |
| `additional_codes` | str | all non-primary codes, e.g. `RC:0450;CDM:10000076` |
| `source_file` | str | provenance |

## Design decisions

- **Stream everything.** CSVs are read with `pandas.read_csv(chunksize=…)`. JSON
  is walked item by item with [`ijson`](https://pypi.org/project/ijson/), and
  each chunk is appended to Parquet through `pyarrow.ParquetWriter`. Peak memory
  depends on chunk size, not file size.
- **Aggregate in DuckDB, not pandas.** Three hospitals come to about 40M rows.
  Loading that into pandas on an 8 GB laptop swapped past 20 GB and never
  finished. DuckDB runs the same summary on the Parquet files in about 2
  minutes with ~3 GB peak memory, and only small result tables reach pandas.
- **One intermediate vocabulary.** Wide CSVs are melted, and JSON is flattened,
  into the column names of the CMS *tall* template. The standardizer only has to
  understand one shape, so the cleaning rules exist in exactly one place.
- **Detect format by content, not extension.** One hospital's `.csv` URL
  redirects to a `.zip`. The pipeline checks magic bytes and the header row instead.
- **Read every CSV column as a string.** Billing codes like revenue code `0636`
  would lose their leading zero if pandas guessed types. Prices are parsed
  explicitly (`"$1,250.00"` → `1250.0`), and anything unparseable becomes NaN
  instead of raising an error.
- **A primary code plus all other codes.** Most items carry several codes (for
  example a CDM line plus a revenue code). Picking one by priority makes "all
  prices for CPT 70450" a simple filter, and `additional_codes` keeps the rest.
- **Strict matching to cms-hpt.txt.** Health systems list dozens of locations
  in one file. Downloading the wrong hospital's prices would be a silent error,
  so matching requires a high similarity score or an exact `location_name`.
- **Polite, honest HTTP.** The client sends an identifying User-Agent, retries
  with exponential backoff, and honors `Retry-After`. It does not disguise
  itself to get past bot protection. Hospitals that block automated access can
  be downloaded by hand and listed with `mrf_url`.
- **Atomic writes.** Downloads and Parquet outputs are written to `.part` files
  and renamed only on success.

## Lessons from the real data

- Ascension's server rejects any User-Agent containing `python-requests` (HTTP 406).
- Each "CSV" URL actually serves a ~250 MB zip that expands to a 3–4 GB CSV.
- The files use the newer **v3.0.0** template. It adds `median_amount`,
  `10th_percentile`, `90th_percentile`, and `count`, and drops `billing_class`.
- Most items carry a chargemaster (CDM) code plus a revenue code (RC) such as
  `636` ("drugs"). Revenue codes are broad categories, so CDM must outrank RC
  when picking the primary code, or thousands of drugs collapse into one "code".
- `hospital_name` in the file is the health system ("Ascension Seton"), not the
  hospital, so the pipeline labels rows with the name from `hospitals.csv`.
- Some major Austin systems were not reachable automatically. St. David's (HCA)
  returns HTTP 429 to non-browser clients, and Baylor Scott & White has no
  `cms-hpt.txt` at its domain root.

## Project layout

```
data/
  hospitals.csv          input list (tracked)
  manifest.json          download log (generated)
  raw/  processed/       large files (git-ignored)
src/hpt/
  download.py            cms-hpt.txt discovery + streaming download
  parse.py               format detection + tall/wide/JSON streaming parsers
  standardize.py         cleaning + code resolution → standardized schema
  schema.py              column vocabularies and the Arrow schema
  pipeline.py            parse → standardize → Parquet
  summary.py             summary stats and data-quality checks
  cli.py                 `hpt` command
notebooks/               exploration
tests/                   pytest suite, with the same fixture data in all 3 formats
```

## Roadmap

- [ ] Expand to more Texas hospitals (HCA/St. David's, Baylor Scott & White, UT Health)
- [ ] Normalize payer names across hospitals (`"BCBS TX"` vs `"Blue Cross Blue Shield of Texas"`)
- [ ] Price-variation analysis: same CPT code across hospitals and payers
- [ ] Dashboard
