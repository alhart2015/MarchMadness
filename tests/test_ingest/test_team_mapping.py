"""The single external-name -> TeamID resolver (src/ingest/team_mapping.py)."""
import pandas as pd
import pytest

from src.config import data_path
from src.ingest.team_mapping import (TeamResolver, UnknownTeamNames, resolve_kenpom_ids,
                                     resolve_vegas_names)

TEAMS = pd.DataFrame({"TeamID": [1280, 1290, 1383, 1384, 1305],
                      "TeamName": ["Mississippi St", "MS Valley St", "St Francis NY",
                                   "St Francis PA", "Nevada"]})
SPELLINGS = pd.DataFrame({"TeamNameSpelling": ["mississippi st.", "st francis (ny)", "st francis (pa)"],
                          "TeamID": [1280, 1383, 1384]})


def resolver(overrides=None):
    ov = pd.DataFrame(overrides or [], columns=["external_name", "kaggle_team_id"])
    return TeamResolver(TEAMS, SPELLINGS, ov)


def test_exact_after_normalization():
    r = resolver()
    assert r.resolve("  MISSISSIPPI_ST. ") == 1280
    assert r.resolve("Nevada") == 1305


def test_punctuation_free_match_only_when_unambiguous():
    r = resolver()
    assert r.resolve("MS-Valley St") == 1290
    # 'stfrancis' alone would fit NY and PA; it must not guess
    with pytest.raises(UnknownTeamNames):
        r.resolve("St Francis")


def test_no_fuzzy_guessing_and_report_lists_every_unknown():
    r = resolver()
    with pytest.raises(UnknownTeamNames) as e:
        r.resolve_all(["Mississippi Valley St.", "Nevada", "Nevada Wolf"])
    msg = str(e.value)
    assert "'Mississippi Valley St.'" in msg and "'Nevada Wolf'" in msg
    assert msg.count("closest") == 2  # 'Nevada' resolved, so not listed


def test_overrides_win_and_blank_marks_non_d1():
    r = resolver([("Mississippi Valley St.", 1290), ("Saint Francis", 1384),
                  ("mississippi st.", 1290), ("Chaminade", None)])
    got = r.resolve_all(["Mississippi Valley St.", "Saint Francis", "Mississippi St.", "Chaminade"])
    assert got == {"Mississippi Valley St.": 1290, "Saint Francis": 1384, "Mississippi St.": 1290}
    assert r.resolve("Chaminade") is None


@pytest.mark.parametrize("overrides, match", [
    ([("Foo", 9999)], "not a TeamID"),
    ([("Foo", 1280), ("FOO ", 1290)], "duplicate override"),
])
def test_bad_overrides_raise(overrides, match):
    with pytest.raises(ValueError, match=match):
        resolver(overrides)


def test_kenpom_rejects_two_rows_of_one_season_on_one_team():
    kp = pd.DataFrame({"YEAR": [2008, 2008, 2009], "TEAM NO": [1, 2, 3],
                       "TEAM": ["Mississippi St.", "Mississippi St", "Mississippi St."]})
    with pytest.raises(ValueError, match="both resolve to TeamID 1280"):
        resolve_kenpom_ids(kp, resolver())
    ok = resolve_kenpom_ids(kp[kp["TEAM NO"] != 2], resolver())
    assert ok == {1: 1280, 3: 1280}  # same team in different seasons is fine


def test_vegas_names_skip_non_d1_and_raise_on_unknown():
    df = pd.DataFrame({"home": ["Nevada", "Chaminade"], "road": ["Mississippi St.", "Nevada"]})
    r = resolver([("Chaminade", None)])
    assert resolve_vegas_names(df, r) == {"Nevada": 1305, "Mississippi St.": 1280}
    with pytest.raises(UnknownTeamNames):
        resolve_vegas_names(df.assign(road=["Nevada Wolf", "Nevada"]), r)


def test_repo_overrides_file_is_valid():
    mania = data_path("mania_dir")
    if not (mania / "MTeams.csv").exists():
        pytest.skip("raw Mania data not present")
    data = {"teams": pd.read_csv(mania / "MTeams.csv"),
            "spellings": pd.read_csv(mania / "MTeamSpellings.csv", encoding="latin-1")}
    TeamResolver.from_data(data)  # raises on duplicate or unknown TeamIDs
