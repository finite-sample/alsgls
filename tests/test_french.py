"""The source header precedes the entire table, including pre-1990 rows."""

from pathlib import Path
from runpy import run_path

import pytest

pytest.importorskip("pandas")
_example = Path(__file__).resolve().parents[1] / "examples" / "real_data_fama_french.py"
_monthly_table = run_path(str(_example))["_monthly_table"]


def test_industry_names_sentinels_and_first_panel():
    panel = _monthly_table(
        "Monthly returns\n,Agric,Food \n198912,1,2\n199001,-3,4\n"
        "199002,-99.99,8\n199003,9,-999\n\nEqual weights\n,Agric,Food\n199001,7,8"
    )
    assert list(panel) == ["Agric", "Food"]
    assert panel.index.strftime("%Y%m").tolist() == ["199001"]
    assert panel.values.tolist() == [[-3, 4]]


@pytest.mark.parametrize(
    "data", ["199001,1,2", ",A,A\n199001,1,2", ",A,B\n199001,1,2\n199001,3,4"]
)
def test_malformed_tables_fail(data):
    with pytest.raises(ValueError, match=r"header|unique|Duplicate"):
        _monthly_table(data)
