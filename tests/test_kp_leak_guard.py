"""Guard: KenPom features cannot include columns populated after the NCAA
tournament (ROUND = how far the team went).

Findings: docs/notes/2026-05-04-massey-kenpom-leak-audit.md
"""
import pytest

from src.features.team_season import KP_COLS, KP_POST_TOURNAMENT_COLUMNS, check_kp_cols, compute_base_features


def test_production_kp_cols_pass():
    check_kp_cols(KP_COLS)
    assert not set(KP_COLS) & KP_POST_TOURNAMENT_COLUMNS


@pytest.mark.parametrize("cols", [["KADJ EM", "ROUND"], ["ROUND"]])
def test_round_in_kp_cols_raises(cols):
    with pytest.raises(ValueError, match="ROUND"):
        check_kp_cols(cols)


def test_feature_builder_enforces_the_guard():
    # The guard runs before any data is touched.
    with pytest.raises(ValueError, match="ROUND"):
        compute_base_features({}, {}, kp_cols=["KADJ EM", "ROUND"])
