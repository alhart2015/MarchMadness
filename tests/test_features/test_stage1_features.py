"""End-to-end build of the stage-1 feature set from raw data (slow)."""
import pytest


@pytest.mark.slow
def test_build_stage1_features_end_to_end():
    from src.features.stage1 import build_stage1_features
    from src.features.team_season import KP_POST_TOURNAMENT_COLUMNS

    fs = build_stage1_features(verbose=False)
    fm = fs.feature_matrix

    # one row per seeded team-season
    assert not fm.duplicated(["TeamID", "Season"]).any()
    assert fm["seed"].notna().all()
    assert fm["Season"].min() == 2003 and fm["Season"].nunique() >= 20

    # features are numeric, never identifiers or labels
    assert not set(fs.feature_cols) & {"TeamID", "Season", "seed"}
    assert not {f"kp_{c}" for c in KP_POST_TOURNAMENT_COLUMNS} & set(fs.feature_cols)
    assert all(fm[c].dtype.kind in "fiu" for c in fs.feature_cols)
    assert {"adj_em", "vegas_avg_spread", "late_adj_em", "coach_career_winpct"} <= set(fs.feature_cols)

    # every tournament team has a feature row; top-80 sets cover every season
    played = set(zip(fs.tourney.Season, fs.tourney.WTeamID)) | set(zip(fs.tourney.Season, fs.tourney.LTeamID))
    assert played <= set(zip(fm.Season, fm.TeamID))
    assert set(fm["Season"].unique()) <= set(fs.top_n_by_season)
