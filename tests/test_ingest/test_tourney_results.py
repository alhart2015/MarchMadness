"""Hand-added tournament results (config data.tourney_results_extra)."""
import pandas as pd
import pytest

from src.config import extra_tourney_results_paths
from src.ingest.raw import COMPACT_COLS, validate_extra_tourney_results

SEEDS = pd.DataFrame({"Season": [2030] * 4 + [2029] * 2,
                      "TeamID": [1, 2, 3, 4, 1, 2], "Seed": ["W01", "W02", "W03", "W04", "W01", "W02"]})
BUNDLE = pd.DataFrame([[2029, 136, 1, 70, 2, 60, "N", 0]], columns=COMPACT_COLS)


def _extra(rows=None):
    rows = rows or [[2030, 136, 1, 70, 4, 60, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0],
                    [2030, 138, 1, 80, 2, 75, "N", 0]]
    return pd.DataFrame(rows, columns=COMPACT_COLS)


def test_valid_bracket_passes_unchanged():
    extra = _extra()
    pd.testing.assert_frame_equal(validate_extra_tourney_results(extra, BUNDLE, SEEDS), extra)


def test_season_the_bundle_already_has_raises():
    with pytest.raises(ValueError, match="bundle already has seasons \\[2029\\]"):
        validate_extra_tourney_results(_extra([[2029, 136, 1, 70, 2, 60, "N", 0]]), BUNDLE, SEEDS)


@pytest.mark.parametrize("rows, msg", [
    ([[2030, 100, 1, 70, 4, 60, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0],
      [2030, 138, 1, 80, 2, 75, "N", 0]], "DayNum before"),
    ([[2030, 136, 1, 60, 4, 70, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0],
      [2030, 138, 1, 80, 2, 75, "N", 0]], "WScore <= LScore"),
    ([[2030, 136, 1, 70, 9, 60, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0],
      [2030, 138, 1, 80, 2, 75, "N", 0]], "unseeded teams \\[9\\]"),
    ([[2030, 136, 1, 70, 4, 60, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0],
      [2030, 138, 1, 80, 4, 75, "N", 0]], "loses twice"),
    ([[2030, 136, 1, 70, 4, 60, "N", 0], [2030, 136, 2, 66, 3, 64, "N", 0]], "2 unbeaten teams"),
])
def test_malformed_results_raise(rows, msg):
    with pytest.raises(ValueError, match=msg):
        validate_extra_tourney_results(_extra(rows), BUNDLE, SEEDS)


def test_wrong_columns_raise():
    with pytest.raises(ValueError, match="columns must be"):
        validate_extra_tourney_results(_extra().drop(columns="NumOT"), BUNDLE, SEEDS)


def test_config_extra_paths_default_to_none(sample_config):
    assert extra_tourney_results_paths(sample_config) == []
    cfg = {**sample_config, "data": {**sample_config["data"], "tourney_results_extra": ["data/x.csv"]}}
    (path,) = extra_tourney_results_paths(cfg)
    assert path.parts[-2:] == ("data", "x.csv") and path.is_absolute()


def test_compact_and_detailed_views_hold_the_same_games():
    """Every reader sees the same tournament games, extras included."""
    from src.config import data_path
    from src.ingest.raw import load_tourney_results

    if not (data_path("mania_dir") / "MNCAATourneyCompactResults.csv").exists():
        pytest.skip("raw data missing -- tar -xzf data/training_data.tar.gz -C data/raw/")
    key = ["Season", "WTeamID", "LTeamID"]
    compact = load_tourney_results()
    detailed = load_tourney_results(detailed=True)
    first = detailed["Season"].min()
    c = set(map(tuple, compact.loc[compact.Season >= first, key].values))
    d = set(map(tuple, detailed[key].values))
    assert c == d
    assert set(compact.Season) == set(detailed.Season) | set(compact.Season[compact.Season < first])
