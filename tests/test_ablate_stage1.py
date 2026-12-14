"""Tests for src.ablate_stage1 planning (the LOSO runs are covered by
tests/test_models/test_loso.py)."""
import pytest

from src.ablate_stage1 import GROUPS, ablation_plan


def test_plan_starts_with_baseline_then_every_group():
    plan = ablation_plan()
    assert plan[0] == ("baseline", [])
    assert [t for t, _ in plan[1:]] == list(GROUPS)


def test_plan_single_features_and_named_groups():
    assert ablation_plan(features=["late_sos"]) == [("baseline", []), ("late_sos", ["late_sos"])]
    assert ablation_plan(groups=["coach"]) == [("baseline", []), ("coach", GROUPS["coach"])]


def test_unknown_group_raises():
    with pytest.raises(ValueError, match="unknown groups"):
        ablation_plan(groups=["nope"])
