"""Column vocabularies: the CMS template names parsers emit, and the standardized output.

Data flows through two vocabularies:

1. **Canonical CMS tall columns** (:class:`Cms`). These are the exact headers of
   the CMS "tall" CSV template. Every parser emits them, whatever the source
   format: wide CSVs are melted into them and JSON is flattened into them.
2. **Standardized columns** (:data:`STANDARD_COLUMNS`). This is the analysis-friendly
   table written to Parquet by :mod:`hpt.standardize`.

Billing codes are kept in the CMS shape (``code|1``, ``code|1|type``,
``code|2`` ...) until standardization, which picks the primary code.
"""

from __future__ import annotations

import pyarrow as pa


class Cms:
    """Canonical CMS tall-template column names (lowercase, no spaces around pipes)."""

    DESCRIPTION = "description"
    SETTING = "setting"
    BILLING_CLASS = "billing_class"
    MODIFIERS = "modifiers"
    PAYER = "payer_name"
    PLAN = "plan_name"
    GROSS = "standard_charge|gross"
    CASH = "standard_charge|discounted_cash"
    NEG_DOLLAR = "standard_charge|negotiated_dollar"
    NEG_PCT = "standard_charge|negotiated_percentage"
    NEG_ALGO = "standard_charge|negotiated_algorithm"
    METHODOLOGY = "standard_charge|methodology"
    ESTIMATED = "estimated_amount"
    MIN = "standard_charge|min"
    MAX = "standard_charge|max"

    @staticmethod
    def code(slot: int) -> str:
        return f"code|{slot}"

    @staticmethod
    def code_type(slot: int) -> str:
        return f"code|{slot}|type"


TEXT_COLUMNS: tuple[str, ...] = (
    "hospital",
    "billing_code",
    "code_type",
    "description",
    "setting",
    "billing_class",
    "payer",
    "plan",
    "negotiated_algorithm",
    "methodology",
    "modifiers",
    "additional_codes",
    "source_file",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "negotiated_dollar",
    "gross_charge",
    "discounted_cash",
    "negotiated_percentage",
    "estimated_amount",
    "min_charge",
    "max_charge",
)

# Final column order: identifiers, then prices, then supporting detail.
STANDARD_COLUMNS: list[str] = [
    "hospital",
    "billing_code",
    "code_type",
    "description",
    "setting",
    "billing_class",
    "payer",
    "plan",
    "negotiated_dollar",
    "gross_charge",
    "discounted_cash",
    "negotiated_percentage",
    "negotiated_algorithm",
    "estimated_amount",
    "min_charge",
    "max_charge",
    "methodology",
    "modifiers",
    "additional_codes",
    "source_file",
]

# CMS column -> standardized column, for the 1:1 mappings (codes are handled separately).
CMS_TO_STANDARD: dict[str, str] = {
    Cms.DESCRIPTION: "description",
    Cms.SETTING: "setting",
    Cms.BILLING_CLASS: "billing_class",
    Cms.MODIFIERS: "modifiers",
    Cms.PAYER: "payer",
    Cms.PLAN: "plan",
    Cms.GROSS: "gross_charge",
    Cms.CASH: "discounted_cash",
    Cms.NEG_DOLLAR: "negotiated_dollar",
    Cms.NEG_PCT: "negotiated_percentage",
    Cms.NEG_ALGO: "negotiated_algorithm",
    Cms.METHODOLOGY: "methodology",
    Cms.ESTIMATED: "estimated_amount",
    Cms.MIN: "min_charge",
    Cms.MAX: "max_charge",
}

ARROW_SCHEMA = pa.schema(
    [
        (name, pa.float64() if name in NUMERIC_COLUMNS else pa.string())
        for name in STANDARD_COLUMNS
    ]
)

assert set(STANDARD_COLUMNS) == set(TEXT_COLUMNS) | set(NUMERIC_COLUMNS)
