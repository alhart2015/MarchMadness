"""Tests for src/score_chalk_brackets.score_pairwise_path."""
import pytest
from src.score_chalk_brackets import score_pairwise_path


def test_missing_pairwise_path_raises():
    with pytest.raises(FileNotFoundError):
        score_pairwise_path("output/this_does_not_exist.csv")
