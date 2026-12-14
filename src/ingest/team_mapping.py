"""Team name fuzzy matching between data sources."""

import logging
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)


def apply_overrides(
    external_names: list[str], overrides_path: str | Path | None
) -> dict[str, int]:
    """Load manual overrides CSV and return {external_name: kaggle_team_id}."""
    if overrides_path is None:
        return {}
    path = Path(overrides_path)
    if not path.exists():
        logger.warning("Overrides file not found: %s", path)
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["external_name"], df["kaggle_team_id"]))


def build_team_mapping(
    kaggle_teams: pd.DataFrame,
    external_names: list[str],
    overrides_path: str | None,
    auto_threshold: int = 85,
    review_threshold: int = 70,
) -> dict[str, int]:
    """Map external team names to Kaggle TeamIDs.

    Returns dict of {external_name: TeamID} for matched teams.
    Names below review_threshold are dropped. Names between
    review_threshold and auto_threshold are logged as warnings.
    """
    # Apply overrides first
    overrides = apply_overrides(external_names, overrides_path)
    mapping = dict(overrides)

    # Build choices dict: {kaggle_name: team_id}
    choices = dict(zip(kaggle_teams["TeamName"], kaggle_teams["TeamID"]))

    remaining = [n for n in external_names if n not in mapping]
    for name in remaining:
        result = process.extractOne(
            name, choices.keys(), scorer=fuzz.token_sort_ratio
        )
        if result is None:
            continue
        match_name, score, _ = result
        if score >= auto_threshold:
            mapping[name] = choices[match_name]
        elif score >= review_threshold:
            logger.warning(
                "Low-confidence match: '%s' -> '%s' (score=%d). Review manually.",
                name,
                match_name,
                score,
            )
            mapping[name] = choices[match_name]
        else:
            logger.info("No match for '%s' (best: '%s', score=%d)", name, match_name, score)

    return mapping


# ---------------------------------------------------------------------------
# Production resolvers (moved verbatim from the old enhanced_model scripts, 2026-12-14).
# The stage-1 features use these two, not build_team_mapping above; folding
# all three into one algorithm changes mappings, so it is its own measured
# change (issue #47).
# ---------------------------------------------------------------------------

def build_kenpom_to_kaggle_map(
    kenpom: pd.DataFrame,
    teams: pd.DataFrame,
    spellings: pd.DataFrame,
) -> dict[int, int]:
    """KenPom TEAM NO -> Kaggle TeamID: exact spelling, exact MTeams name,
    then fuzzy (token_sort >= 75) against MTeams names, then spellings."""
    spell_map = {str(r["TeamNameSpelling"]).lower().strip(): int(r["TeamID"])
                 for _, r in spellings.iterrows()}
    kaggle_names = {}
    for _, row in teams.iterrows():
        kaggle_names[row["TeamName"]] = int(row["TeamID"])
        kaggle_names[row["TeamName"].lower()] = int(row["TeamID"])

    mapping = {}
    for _, row in kenpom[["TEAM NO", "TEAM"]].drop_duplicates("TEAM NO").iterrows():
        kp_id = int(row["TEAM NO"])
        kp_name = str(row["TEAM"]).strip()
        if kp_name.lower() in spell_map:
            mapping[kp_id] = spell_map[kp_name.lower()]
            continue
        if kp_name in kaggle_names:
            mapping[kp_id] = kaggle_names[kp_name]
            continue
        result = process.extractOne(
            kp_name, list(teams["TeamName"].values), scorer=fuzz.token_sort_ratio
        )
        if result and result[1] >= 75:
            mapping[kp_id] = kaggle_names[result[0]]
        else:
            result2 = process.extractOne(
                kp_name.lower(), list(spellings["TeamNameSpelling"].values),
                scorer=fuzz.token_sort_ratio,
            )
            if result2 and result2[1] >= 75:
                mapping[kp_id] = spell_map.get(result2[0].lower(), -1)
    return mapping


def build_vegas_name_lookup(teams: pd.DataFrame, spellings: pd.DataFrame) -> dict[str, int]:
    """Normalised name -> TeamID from MTeamSpellings, falling back to MTeams."""
    name_to_id: dict[str, int] = {}
    for _, row in spellings.iterrows():
        name_to_id[str(row["TeamNameSpelling"]).lower().strip().replace("_", " ")] = int(row["TeamID"])
    for _, row in teams.iterrows():
        name = str(row["TeamName"]).lower().strip()
        if name not in name_to_id:
            name_to_id[name] = int(row["TeamID"])
    return name_to_id


def resolve_vegas_name(raw_name: str, name_to_id: dict, fuzzy_cache: dict) -> int | None:
    """Prediction Tracker team name -> TeamID: exact, else fuzzy
    (token_sort >= 80) against the lookup. None when nothing matches."""
    norm = raw_name.lower().strip().replace("_", " ")
    if norm in name_to_id:
        return name_to_id[norm]
    if norm in fuzzy_cache:
        return fuzzy_cache[norm]
    result = process.extractOne(norm, list(name_to_id.keys()), scorer=fuzz.token_sort_ratio)
    tid = name_to_id[result[0]] if result and result[1] >= 80 else None
    fuzzy_cache[norm] = tid
    return tid
