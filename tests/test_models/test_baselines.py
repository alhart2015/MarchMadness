"""Tests for src.models.baselines."""
import pytest

from src.models.baselines import seed_baseline_prob


def test_seed_baseline_prob():
    # 1-seed vs 16-seed: should strongly favor 1-seed
    assert seed_baseline_prob(1, 16) > 0.9
    # Equal seeds: should be ~0.5
    assert seed_baseline_prob(8, 8) == pytest.approx(0.5, abs=0.01)
    # Symmetric: 16 vs 1 strongly favors the opponent
    assert seed_baseline_prob(16, 1) < 0.1
