"""Base team-season features: one row per tournament team per season.

Adjusted efficiency, four factors, 30-day rolling efficiency, recent form,
Massey ordinals, conference strength, KenPom/Barttorvik aggregates, seed.
Moved from src/enhanced_model.py (compute_all_features), 2026-12-14.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from src.config import first_season
from src.features.efficiency import compute_adjusted_efficiency
from src.features.four_factors import compute_four_factors, estimate_possessions
from src.ingest.raw import MASSEY_SYSTEMS

logger = logging.getLogger(__name__)

# Pre-tournament KenPom/Barttorvik rating columns used as features.
KP_COLS = [
    "KADJ EM", "KADJ O", "KADJ D", "BARTHAG", "TALENT", "EXP",
    "ELITE SOS", "WAB", "EFG%", "EFG%D", "TOV%", "TOV%D",
    "OREB%", "DREB%", "FTR", "FTRD", "K TEMPO",
]
# The KenPom Barttorvik file also ships post-tournament labels (ROUND:
# 1=champion, 64=R64 loss). Using one as a feature leaks holdout-season
# results into LOSO test rows (docs/notes/2026-05-04-massey-kenpom-leak-audit.md).
KP_POST_TOURNAMENT_COLUMNS = frozenset({"ROUND"})


def check_kp_cols(kp_cols) -> None:
    leaked = set(kp_cols) & KP_POST_TOURNAMENT_COLUMNS
    if leaked:
        raise ValueError(
            f"kp_cols includes post-tournament leak columns: {sorted(leaked)}. "
            "These are populated after NCAA games and must not be features. "
            "See docs/notes/2026-05-04-massey-kenpom-leak-audit.md."
        )


def parse_seed_number(seed_str: str) -> int:
    """Numeric seed from strings like 'W01', 'X16a'."""
    match = re.search(r"(\d+)", str(seed_str))
    return int(match.group(1)) if match else 16


def compute_base_features(data: dict, kp_to_kaggle: dict[int, int],
                          kp_cols=KP_COLS) -> pd.DataFrame:
    """Feature rows for seeded teams. `data` is src.ingest.raw.load_raw_data()."""
    check_kp_cols(kp_cols)
    reg = data["reg_season"]
    seeds = data["seeds"]
    massey = data["massey"]
    conferences = data["conferences"]
    kenpom = data["kenpom"]

    # Determine seasons range (use regular season data as reference)
    seasons = sorted(reg["Season"].unique())
    # Only process seasons where we have detailed results (2003+)
    seasons = [s for s in seasons if s >= first_season()]


    all_rows = []

    for season in seasons:
        season_reg = reg[reg["Season"] == season]
        if len(season_reg) == 0:
            continue

        # -- 2a: Adjusted efficiency (full season) -----------------------
        try:
            eff = compute_adjusted_efficiency(reg, season, iterations=10)
        except Exception as e:
            logger.warning("Efficiency computation failed for %d: %s", season, e)
            eff = pd.DataFrame(columns=["TeamID", "adj_oe", "adj_de", "adj_em", "adj_tempo"])

        # -- 2b: Four factors ---------------------------------------------
        try:
            ff = compute_four_factors(reg, season)
        except Exception as e:
            logger.warning("Four factors failed for %d: %s", season, e)
            ff = pd.DataFrame(columns=["TeamID"])

        # -- 2c: Rolling efficiency (last 30 days) -----------------------
        max_day = season_reg["DayNum"].max()
        recent_games = season_reg[season_reg["DayNum"] > max_day - 30]

        # Build per-game records for recent window
        recent_rows = []
        for _, g in recent_games.iterrows():
            w_poss = estimate_possessions(g["WFGA"], g["WOR"], g["WTO"], g["WFTA"])
            l_poss = estimate_possessions(g["LFGA"], g["LOR"], g["LTO"], g["LFTA"])
            poss = (w_poss + l_poss) / 2
            if poss > 0:
                recent_rows.append({
                    "TeamID": g["WTeamID"], "pts": g["WScore"],
                    "pts_allowed": g["LScore"], "poss": poss, "win": 1,
                    "DayNum": g["DayNum"],
                })
                recent_rows.append({
                    "TeamID": g["LTeamID"], "pts": g["LScore"],
                    "pts_allowed": g["WScore"], "poss": poss, "win": 0,
                    "DayNum": g["DayNum"],
                })

        recent_df = pd.DataFrame(recent_rows)
        rolling_eff = {}
        if not recent_df.empty:
            for tid, grp in recent_df.groupby("TeamID"):
                rolling_eff[tid] = {
                    "rolling_oe": 100 * grp["pts"].sum() / grp["poss"].sum(),
                    "rolling_de": 100 * grp["pts_allowed"].sum() / grp["poss"].sum(),
                    "win_pct_30d": grp["win"].mean(),
                }

        # -- 2d: Recent form features ------------------------------------
        # All games for the season
        w_games = season_reg[["WTeamID", "WScore", "LScore", "DayNum"]].rename(
            columns={"WTeamID": "TeamID", "WScore": "pts", "LScore": "pts_allowed"}
        ).assign(win=1)
        l_games = season_reg[["LTeamID", "LScore", "WScore", "DayNum"]].rename(
            columns={"LTeamID": "TeamID", "LScore": "pts", "WScore": "pts_allowed"}
        ).assign(win=0)
        all_games = pd.concat([w_games, l_games]).sort_values("DayNum")

        form_features = {}
        for tid, grp in all_games.groupby("TeamID"):
            last10 = grp.tail(10)
            season_avg_pts = grp["pts"].mean()
            last10_avg_pts = last10["pts"].mean()
            form_features[tid] = {
                "win_pct_last10": last10["win"].mean(),
                "avg_mov_last10": (last10["pts"] - last10["pts_allowed"]).mean(),
                "scoring_trend": last10_avg_pts - season_avg_pts,
                "season_win_pct": grp["win"].mean(),
                "season_avg_mov": (grp["pts"] - grp["pts_allowed"]).mean(),
            }

        # -- 2e: Massey ordinals ------------------------------------------
        season_massey = massey[massey["Season"] == season]
        massey_features = {}
        if not season_massey.empty:
            for system in MASSEY_SYSTEMS:
                sys_ranks = season_massey[season_massey["SystemName"] == system]
                for _, row in sys_ranks.iterrows():
                    tid = int(row["TeamID"])
                    if tid not in massey_features:
                        massey_features[tid] = {}
                    massey_features[tid][f"massey_{system}"] = row["OrdinalRank"]

            # Composite rank
            for tid, feats in massey_features.items():
                ranks = [v for k, v in feats.items() if k.startswith("massey_")]
                if ranks:
                    massey_features[tid]["massey_composite"] = np.mean(ranks)

        # -- 2f: Conference strength --------------------------------------
        season_conf = conferences[conferences["Season"] == season]
        conf_strength = {}
        if not season_conf.empty and not eff.empty:
            conf_merged = season_conf.merge(eff[["TeamID", "adj_em"]], on="TeamID", how="left")
            conf_avg = conf_merged.groupby("ConfAbbrev")["adj_em"].mean()
            team_conf = dict(zip(season_conf["TeamID"], season_conf["ConfAbbrev"]))
            for tid, conf_abbrev in team_conf.items():
                if conf_abbrev in conf_avg.index:
                    conf_strength[tid] = conf_avg[conf_abbrev]

        # -- 2g: KenPom/Barttorvik season aggregates ---------------------
        # Pre-tournament columns only (KP_COLS, guarded above).
        kp_season = kenpom[kenpom["YEAR"] == season]
        kp_features = {}
        for _, row in kp_season.iterrows():
            kp_id = int(row["TEAM NO"])
            kaggle_id = kp_to_kaggle.get(kp_id)
            if kaggle_id is None:
                continue
            feats = {}
            for col in kp_cols:
                if col in row.index and pd.notna(row[col]):
                    feats[f"kp_{col}"] = row[col]
            kp_features[kaggle_id] = feats

        # -- 2h: Seed features -------------------------------------------
        season_seeds = seeds[seeds["Season"] == season]
        seed_map = {}
        for _, row in season_seeds.iterrows():
            seed_map[int(row["TeamID"])] = parse_seed_number(row["Seed"])

        # -- Assemble features for each team in this season ---------------
        all_team_ids = set()
        all_team_ids.update(eff["TeamID"].values if not eff.empty else [])
        all_team_ids.update(seed_map.keys())

        for tid in all_team_ids:
            row_data = {"TeamID": int(tid), "Season": season}

            # Seed
            if tid in seed_map:
                row_data["seed"] = seed_map[tid]

            # Adjusted efficiency
            if not eff.empty:
                eff_row = eff[eff["TeamID"] == tid]
                if not eff_row.empty:
                    for col in ["adj_oe", "adj_de", "adj_em", "adj_tempo"]:
                        row_data[col] = eff_row.iloc[0][col]

            # Four factors
            if not ff.empty:
                ff_row = ff[ff["TeamID"] == tid]
                if not ff_row.empty:
                    for col in ff.columns:
                        if col != "TeamID":
                            row_data[col] = ff_row.iloc[0][col]

            # Rolling efficiency
            if tid in rolling_eff:
                row_data.update(rolling_eff[tid])

            # Recent form
            if tid in form_features:
                row_data.update(form_features[tid])

            # Massey ordinals
            if tid in massey_features:
                row_data.update(massey_features[tid])

            # Conference strength
            if tid in conf_strength:
                row_data["conf_strength"] = conf_strength[tid]

            # KenPom/Barttorvik
            if tid in kp_features:
                row_data.update(kp_features[tid])

            all_rows.append(row_data)


    feature_matrix = pd.DataFrame(all_rows)
    return feature_matrix[feature_matrix["seed"].notna()].copy()
