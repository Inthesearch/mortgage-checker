"""Code vs document guard.

The four rule numbers live in src/calculations.py, but they come from the saved
OSFI and CMHC pages in docs/. If a re-fetch brings a changed page, the code keeps
calculating with the old numbers and every other eval still passes. These tests
fail when the documents and the constants stop agreeing.
"""
import re
from pathlib import Path

from src.calculations import GDS_LIMIT, MQR_FLOOR, RATE_BUFFER, TDS_LIMIT

DOCS = Path(__file__).resolve().parents[1] / "docs"
OSFI = (DOCS / "osfi_mqr.txt").read_text(encoding="utf-8")
CMHC = (DOCS / "cmhc_requirements.txt").read_text(encoding="utf-8")


def test_mqr_floor_still_in_osfi_document():
    assert re.search(rf"{MQR_FLOOR:g}\s*%", OSFI), f"{MQR_FLOOR}% not found in docs/osfi_mqr.txt"


def test_rate_buffer_still_in_osfi_document():
    assert re.search(rf"contract rate plus {RATE_BUFFER:g}\s*%", OSFI), \
        f"'contract rate plus {RATE_BUFFER:g}%' not found in docs/osfi_mqr.txt"


def test_gds_limit_still_in_cmhc_document():
    assert re.search(rf"{GDS_LIMIT:g}\s*%\*?\s*of your gross household income", CMHC), \
        f"{GDS_LIMIT}% GDS limit not found in docs/cmhc_requirements.txt"


def test_tds_limit_still_in_cmhc_document():
    assert re.search(rf"{TDS_LIMIT:g}\s*%\*?\s*of your gross household income", CMHC), \
        f"{TDS_LIMIT}% TDS limit not found in docs/cmhc_requirements.txt"
