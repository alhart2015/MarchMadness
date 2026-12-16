"""The stage-1 feature set: what every stage-1 model trains and is scored on.

build_stage1_features() loads raw data and returns a FeatureSet:
  - feature_matrix: one row per seeded team-season (TeamID, Season, seed,
    features);
  - feature_cols: the model features (67 today);
  - tourney / regular_results: games for labels and supplemental rows;
  - top_n_by_season: top-80 TeamIDs per season, which choose the
    late-season regular-season games added as down-weighted training rows.

Moved from enhanced_model_v3.prepare_loso_inputs, 2026-12-14.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from src.features.coach import compute_coach_features
from src.features.late_season import (
    compute_conf_tourney_features,
    compute_late_season_metrics,
    compute_trajectory_features,
    compute_vegas_trend,
)
from src.features.team_season import compute_base_features
from src.features.vegas import compute_vegas_features, vegas_team_records
from src.ingest.raw import filter_vegas_to_pre_tournament, load_raw_data, load_vegas_lines
from src.ingest.team_mapping import TeamResolver, resolve_kenpom_ids, resolve_vegas_names
from src.ingest.vegas_lines import attach_lines
from src.models.matchup import build_weighted_matchup_data, expand_feature_cols

SUPPLEMENTAL_WEIGHT = 0.25
MAX_NAN_FRACTION = 0.30
NON_FEATURE_COLS = {"TeamID", "Season", "seed"}


@dataclass(frozen=True)
class FeatureSet:
    feature_matrix: pd.DataFrame
    feature_cols: list[str]
    tourney: pd.DataFrame
    regular_results: pd.DataFrame
    top_n_by_season: dict[int, set[int]]

    def without(self, cols) -> "FeatureSet":
        """Same set minus `cols` (for ablations). Unknown names raise."""
        cols = set(cols)
        unknown = cols - set(self.feature_cols)
        if unknown:
            raise ValueError(f"not stage-1 features: {sorted(unknown)}")
        return replace(self, feature_cols=[c for c in self.feature_cols if c not in cols])


def top_n_team_ids(kenpom: pd.DataFrame, kp_to_kaggle: dict, massey: pd.DataFrame,
                   season: int, n: int) -> set[int]:
    """Top-n TeamIDs by KenPom adjusted-EM rank; mean Massey rank where the
    season has no KenPom."""
    kp_season = kenpom[kenpom["YEAR"] == season]
    if not kp_season.empty and "KADJ EM RANK" in kp_season.columns:
        ids = {kp_to_kaggle[int(r["TEAM NO"])]
               for _, r in kp_season[kp_season["KADJ EM RANK"] <= n].iterrows()
               if kp_to_kaggle.get(int(r["TEAM NO"])) is not None}
        if ids:
            return ids
    if massey is not None and not massey.empty:
        season_massey = massey[massey["Season"] == season]
        if not season_massey.empty:
            composite = season_massey.groupby("TeamID")["OrdinalRank"].mean().nsmallest(n)
            return set(composite.index.astype(int))
    return set()


def numeric_feature_cols(fm: pd.DataFrame) -> list[str]:
    cols = [c for c in fm.columns if c not in NON_FEATURE_COLS]
    return fm[cols].select_dtypes(include="number").columns.tolist()


def build_stage1_features(verbose: bool = True) -> FeatureSet:
    say = print if verbose else (lambda *a, **k: None)
    data = load_raw_data()
    resolver = TeamResolver.from_data(data)
    kp_to_kaggle = resolve_kenpom_ids(data["kenpom"], resolver)
    fm = compute_base_features(data, kp_to_kaggle)
    say(f"[features] base: {len(fm):,} seeded team-seasons")

    # Vegas aggregates, from pre-tournament lines only.
    vegas = filter_vegas_to_pre_tournament(load_vegas_lines())
    names = resolve_vegas_names(vegas, resolver)
    vegas_records = vegas_team_records(attach_lines(data["reg_season"], vegas, names))
    fm = fm.merge(compute_vegas_features(vegas_records), on=["TeamID", "Season"], how="left")

    late, traj, conf, vtrend = [], [], [], []
    for season in sorted(fm["Season"].unique()):
        top_100 = top_n_team_ids(data["kenpom"], kp_to_kaggle, data["massey"], season, n=100)
        if top_100:
            df = compute_late_season_metrics(data["reg_season"], season, top_100)
            if not df.empty:
                late.append(df)
        df = compute_trajectory_features(data["reg_season"], season)
        if not df.empty:
            traj.append(df)
        df = compute_conf_tourney_features(data["conf_tourney"], season)
        if not df.empty:
            conf.append(df)
        if not vegas_records.empty:
            df = compute_vegas_trend(vegas_records, season)
            if not df.empty:
                vtrend.append(df)
    for parts in (late, traj, conf, vtrend):
        if parts:
            fm = fm.merge(pd.concat(parts, ignore_index=True), on=["TeamID", "Season"], how="left")

    coach = compute_coach_features(data["tourney"], data["team_coaches"], data["seeds"])
    if not coach.empty:
        fm = fm.merge(coach, on=["TeamID", "Season"], how="left")

    feature_cols = numeric_feature_cols(fm)
    seasons = set(fm["Season"].unique())
    tourney = data["tourney"][data["tourney"]["Season"].isin(seasons)]
    top_80 = {int(s): top_n_team_ids(data["kenpom"], kp_to_kaggle, data["massey"], int(s), n=80)
              for s in sorted(seasons)}

    # Drop features that are > 30% missing in the pooled training matchups.
    # Uses only feature availability (no labels), so pooling seasons is safe.
    X_all, _, _ = build_weighted_matchup_data(
        fm, tourney, data["reg_season"], feature_cols,
        top_n_team_ids=set().union(*top_80.values()),
        supplemental_weight=SUPPLEMENTAL_WEIGHT,
    )
    null_fracs = X_all.isna().mean()
    sparse = {c.removesuffix("_diff") for c in null_fracs[null_fracs > MAX_NAN_FRACTION].index
              if c.endswith("_diff")}
    if sparse:
        say(f"[features] dropping {len(sparse)} sparse features: {sorted(sparse)}")
        feature_cols = [c for c in feature_cols if c not in sparse]
    assert set(expand_feature_cols(feature_cols)) <= set(X_all.columns)

    say(f"[features] {len(feature_cols)} features over {len(seasons)} seasons")
    return FeatureSet(fm, feature_cols, tourney, data["reg_season"], top_80)
