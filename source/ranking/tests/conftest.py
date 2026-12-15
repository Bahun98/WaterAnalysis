"""Shared set-up for the ranking tests.

It puts the SQ3 helper code and the ranking scripts on the path and finds the ranked list. The list is read from
out/ranked_list.csv (made by a run of scripts/rank_pieces.py) when that exists, and otherwise from the delivered
ranked_list.xlsx next to this folder.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

RANKING = Path(__file__).resolve().parent.parent
SOURCE = RANKING.parent
sys.path.insert(0, str(SOURCE / "sq3" / "scripts"))
sys.path.insert(0, str(RANKING / "scripts"))

LIST_CSV = RANKING / "out" / "ranked_list.csv"
LIST_XLSX = RANKING / "ranked_list.xlsx"


@pytest.fixture(scope="session")
def ranked():
    """The ranked list as a table, one row per piece."""
    if LIST_CSV.exists():
        return pd.read_csv(LIST_CSV)
    if LIST_XLSX.exists():
        return pd.read_excel(LIST_XLSX, sheet_name="Ranked list")
    pytest.skip("no ranked list found: run scripts/rank_pieces.py first")


@pytest.fixture(scope="session")
def per_block():
    """The 'Per block' sheet of the delivered workbook."""
    if not LIST_XLSX.exists():
        pytest.skip("ranked_list.xlsx not found")
    return pd.read_excel(LIST_XLSX, sheet_name="Per block")
