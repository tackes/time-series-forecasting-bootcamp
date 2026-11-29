"""Tests for gd.median_board's notebook filter. Run from the repo root:

    GD_SMOKE=1 uv run --project day2_neural/code_full pytest day2_neural/code_full/tests -q
"""

import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("GD_SMOKE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gd_helpers as gd  # noqa: E402


def test_median_board_keeps_this_notebook_and_earlier(monkeypatch):
    labs = ["00 baselines", "05 selected", "05b synthetic", "07 foundation",
            "07b new foundation", "08 hierarchy", "10 ensembles"]
    board = pd.DataFrame({"model": [f"m{k}" for k in range(len(labs))], "lab": labs,
                          "median_rmsse": 0.5, "mean_rmsse": 1.0})
    monkeypatch.setattr(gd.bc, "leaderboard", lambda include_day1=False: board)
    assert set(gd.median_board("07")["lab"]) == set(labs[:4])
    assert set(gd.median_board("07b")["lab"]) == set(labs[:5])
    assert set(gd.median_board("05")["lab"]) == {"00 baselines", "05 selected"}
    assert len(gd.median_board()) == len(labs)


def test_model_guide_rows_follow_the_models_given():
    guide = gd.model_guide(["GFM_05", "Naive", "not_a_model"], names={"GFM_05": "GFM_selected"})
    assert list(guide.index) == ["GFM_05", "Naive", "not_a_model"]
    assert list(guide.columns) == gd.GUIDE_COLUMNS
    assert guide.loc["GFM_05", "notebook"] == "05"
    assert guide.loc["not_a_model"].eq("").all()
    assert all(len(row) == len(gd.GUIDE_COLUMNS) for row in gd.MODEL_GUIDE.values())
