"""Which ranking snapshot of each system becomes a feature."""
import pandas as pd

from src.ingest.raw import MAX_SNAPSHOT_AGE, latest_rankings


def _ranks(*rows):
    return pd.DataFrame([(s, d, n, t, d + t) for s, d, n in rows for t in (1, 2)],
                        columns=["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"])


def _kept(m):
    out = latest_rankings(m)
    assert not out.duplicated(["Season", "SystemName", "TeamID"]).any()
    assert (out["OrdinalRank"] == out["RankingDayNum"] + out["TeamID"]).all()  # rows stay whole
    return {(s, n): d for s, n, d in zip(out.Season, out.SystemName, out.RankingDayNum)}


def test_each_system_keeps_its_own_latest_snapshot():
    m = _ranks((2026, 120, "COL"), (2026, 128, "COL"), (2026, 128, "POM"), (2026, 133, "POM"), (2025, 133, "COL"))
    assert _kept(m) == {(2026, "COL"): 128, (2026, "POM"): 133, (2025, "COL"): 133}


def test_a_system_that_stopped_publishing_is_missing():
    edge = 133 - MAX_SNAPSHOT_AGE
    m = _ranks((2024, 133, "POM"), (2024, edge, "COL"), (2024, edge - 1, "WOL"))
    assert _kept(m) == {(2024, "POM"): 133, (2024, "COL"): edge}


def test_rankings_from_the_tournament_are_never_read():
    m = _ranks((2026, 133, "POM"), (2026, 140, "POM"), (2026, 154, "COL"))
    assert _kept(m) == {(2026, "POM"): 133}
