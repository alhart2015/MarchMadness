"""Pool strategy: the bracket arrays, simulation, public-pick sampling and
pool placement. Real bracket structure (2025 seeds and slots), synthetic
probabilities and picks."""
import numpy as np
import pandas as pd
import pytest

from src.bracket.slots import SeasonBracket, load_season_bracket, slot_round
from src.pool.bracket_pool import Pool, candidates, choose, improve, reach, scores, slot_points
from src.pool.field import build_field
from src.pool.pick10 import team_seeds
from src.pool.public import (check_typing, credit_opening_winners, fit_strengths, load_public_picks, pick_rates,
                             sample_brackets, shares, slot_teams, team_names)

SCORING = [1, 2, 4, 8, 16, 32]


@pytest.fixture(scope="module")
def season():
    return load_season_bracket(2025)


@pytest.fixture(scope="module")
def field(season):
    seed = {t: int(s[1:3]) for s, t in season.seed_to_team.items()}

    def p(a, b):  # better seed favored; ties broken by TeamID
        d = seed[b] - seed[a] + (0.01 if a < b else -0.01)
        return 1 / (1 + np.exp(-0.3 * d))
    ff = {s: season.seed_to_team[strong] for s, strong, _ in season.games if slot_round(s) == 0}
    return build_field(season, p, ff)


def test_field_shape_and_chalk(field):
    assert len(field.teams) == 64 and len(set(field.teams)) == 64
    assert np.bincount(field.rounds)[1:].tolist() == [32, 16, 8, 4, 2, 1]
    chalk = field.fill()
    assert field.is_valid(chalk)
    assert np.allclose(field.prob + field.prob.T, 1)  # antisymmetric, 0.5 on the diagonal


def test_first_four_must_be_given(season):
    with pytest.raises(ValueError, match="First Four"):
        build_field(season, lambda a, b: 0.5, {})


def test_forced_picks(field):
    chalk = field.fill()
    final = len(field.slots) - 1
    underdog = int(np.argmin(field.prob.sum(1)))  # weakest team
    b = field.fill({underdog: 6})
    assert field.is_valid(b) and b[final] == underdog
    assert (b[field.rounds == 1] != chalk[field.rounds == 1]).sum() == 1
    with pytest.raises(ValueError, match="both forced"):
        field.fill({int(field.left[0]): 1, int(field.right[0]): 1})


def test_simulation_is_valid_and_follows_probabilities(field):
    w = field.simulate(20_000, np.random.default_rng(0))
    assert all(field.is_valid(x) for x in w[:200])
    a, b = field.left[0], field.right[0]
    assert abs((w[:, 0] == a).mean() - field.prob[a, b]) < 0.01


def test_pick_rates_match_sampling_and_the_fit_recovers_them(field):
    rng = np.random.default_rng(1)
    s_true = np.exp(rng.normal(size=(64, 7)))
    target = pick_rates(field, s_true)
    assert np.allclose(target[:, 1:].sum(0), [32, 16, 8, 4, 2, 1])
    sampled = sample_brackets(field, s_true, 40_000, rng)
    for r in (1, 4, 6):
        assert np.abs(reach(sampled, field, r) - target[:, r]).max() < 0.015
    s = fit_strengths(field, target)
    assert np.abs(pick_rates(field, s) - target).max() < 1e-3


def test_shares_rescale_incomplete_brackets(field):
    s_true = np.exp(np.random.default_rng(2).normal(size=(64, 7)))
    target = pick_rates(field, s_true)
    picks = pd.DataFrame(target[:, 1:] * 0.98, index=field.teams, columns=range(1, 7))
    q = shares(field, picks)
    assert np.allclose(q[:, 1:], target[:, 1:])
    with pytest.raises(ValueError, match="no public picks"):
        shares(field, picks.iloc[1:])


def test_scores(field):
    pts = slot_points(field, SCORING)
    w = field.simulate(50, np.random.default_rng(3))
    assert (scores(w[0], w[:1], pts) == 192).all()
    s = scores(w, w, pts)
    assert (np.diag(s) == 192).all() and (s <= 192).all()
    b = field.simulate(20, np.random.default_rng(4))
    assert np.array_equal(scores(b, w, pts), ((w[:, None] == b[None]) * pts).sum(2))
    assert np.array_equal(scores(b, w, pts)[:, 3], scores(b[3], w, pts))


def test_pool_placement():
    rng = np.random.default_rng(4)
    opp = rng.integers(1, 100, size=(1000, 500))
    pool = Pool.build(opp, 25)
    top = pool.metrics(np.full(1000, 150))
    assert top["top1"] == 1 and top["beaten"] == 1
    bottom = pool.metrics(np.zeros(1000, dtype=int))
    with pytest.raises(ValueError):
        pool.metrics(np.full(1000, -1))
    assert bottom["top1"] == 0 and bottom["beaten"] == 0
    same = Pool.build(np.full((10, 5), 7), 25).metrics(np.full(10, 7))
    assert np.isclose(same["top1"], 1 / 25) and np.isclose(same["top3"], 3 / 25) and same["beaten"] == 0.5


def test_exact_odds_match_drawn_pools():
    """Against pools drawn one opponent at a time, ties split evenly."""
    rng = np.random.default_rng(6)
    n, draws = 6, 200_000
    crowd = np.array([[3, 3, 4, 5, 5, 5, 6, 8]])
    pool = Pool.build(crowd, n)
    opp = crowd[0][rng.integers(0, 8, size=(draws, n - 1))]
    for ours in (0, 3, 4, 5, 6, 7, 8, 9):
        above, tied = (opp > ours).sum(1), (opp == ours).sum(1)
        for k in (1, 3):
            drawn = np.clip((k - above) / (tied + 1), 0, 1).mean()
            assert abs(pool.values(np.array([ours]), f"top{k}")[0] - drawn) < 0.005
        assert abs(pool.values(np.array([ours]), "beaten")[0] - (1 - (above + tied / 2) / (n - 1)).mean()) < 0.005
    a, e = 3 / 8, 3 / 8  # below and tied with a score of 5
    assert np.isclose(pool.values(np.array([5]), "top1")[0], ((a + e) ** n - a ** n) / (n * e))


def test_expected_winnings():
    pool = Pool.build(np.array([[2, 4, 4, 6]] * 3), 5)
    ours = np.array([1, 4, 9])
    odds = [pool.values(ours, f"top{k}") for k in (1, 2, 3)]
    assert np.allclose(pool.values(ours, (100, 50, 10)), 50 * odds[0] + 40 * odds[1] + 10 * odds[2])
    assert pool.values(ours, (100, 50, 10))[2] == 100  # always first
    # everyone tied: the pot is shared by all five
    assert np.allclose(Pool.build(np.full((1, 4), 7), 5).values(np.array([7]), (100, 50, 10)), 160 / 5)


def test_pool_batches_and_joins():
    rng = np.random.default_rng(7)
    one, two = Pool.build(rng.integers(0, 20, (30, 40)), 10), Pool.build(rng.integers(0, 35, (20, 40)), 10)
    both = Pool.join([one, two])
    ours = rng.integers(0, 40, size=(50, 3))
    for goal in ("top1", "top3", "beaten", (90, 30, 5)):
        v = both.values(ours, goal)
        assert np.array_equal(v[:, 1], both.values(ours[:, 1], goal))
        assert np.allclose(both.judge(goal)(ours), v.mean(0))
        assert np.array_equal(v, np.concatenate([one.values(ours[:30], goal), two.values(ours[30:], goal)]))
    with pytest.raises(ValueError, match="differ"):
        Pool.join([one, Pool.build(np.ones((5, 40), dtype=int), 11)])


def test_choose_prefers_the_likelier_champion_only_in_a_near_tie():
    base, best = np.zeros(1000), np.full(1000, 0.100)
    values = np.stack([base, best, best - 0.002, best - 0.02], axis=1)
    assert choose(values) == 1
    assert choose(values, prefer=np.array([0, 1, 2, 3])) == 2  # the third costs too much
    assert choose(values, prefer=np.array([0, 2, 1, 3])) == 1
    noisy = best + np.random.default_rng(8).normal(size=1000)
    assert choose(np.stack([base, noisy, noisy.mean() + base - 1e-6], axis=1), prefer=np.array([0, 1, 2])) == 2


def test_candidates_and_improve(field):
    rng = np.random.default_rng(5)
    w = field.simulate(2_000, rng)
    cands = candidates(field, w, n_champ=4, n_f4=2)
    assert len(cands) == 4 * 2 ** 3 * 2
    final = len(field.slots) - 1
    for f in cands[:20]:
        b = field.fill(f)
        champ = [t for t, r in f.items() if r == 6][0]
        assert field.is_valid(b) and b[final] == champ
    pts = slot_points(field, SCORING)
    judge = lambda b: float(scores(b, w, pts).mean())
    f, best, value = improve(field, cands[0], judge)
    assert field.is_valid(best) and value >= judge(field.fill(cands[0]))


def test_first_four_winners_given_or_missing(season):
    from src.pool.run_bracket import first_four_winners
    ff = [(s, season.seed_to_team[a], season.seed_to_team[b]) for s, a, b in season.games if slot_round(s) == 0]
    none = pd.DataFrame(columns=["Season", "WTeamID", "LTeamID"])
    with pytest.raises(ValueError, match="--first-four"):
        first_four_winners(season, none)
    weak = [b for _, _, b in ff]
    assert first_four_winners(season, none, [str(t) for t in weak]) == {s: b for s, _, b in ff}
    with pytest.raises(ValueError, match="one winner per First Four game"):
        first_four_winners(season, none, weak[:-1])
    with pytest.raises(ValueError, match="one winner per First Four game"):
        first_four_winners(season, none, [ff[0][1], ff[0][2]] + weak[2:])  # both teams of one game


@pytest.fixture(scope="module")
def expanded(season):
    """2025's bracket with 2027's opening round: 76 teams, 12 games. The eight
    new teams join lines that had one team in 2025."""
    seeds, games = dict(season.seed_to_team), list(season.games)
    single = [r + n for n in ("16", "15", "12", "11") for r in "WXYZ" if r + n in seeds][:8]
    for i, ref in enumerate(single):
        seeds[ref + "a"], seeds[ref + "b"] = seeds.pop(ref), 9001 + i
        games.insert(0, (ref, ref + "a", ref + "b"))
    return SeasonBracket(2027, games, seeds)


def test_76_team_field_works_end_to_end(expanded):
    from src.pool.run_bracket import first_four_winners, opening_games
    results = pd.DataFrame(columns=["Season", "WTeamID", "LTeamID"])
    games = opening_games(expanded)
    assert len(expanded.teams) == 76 and len(games) == 12
    p = lambda a, b: 0.7 if a < b else 0.3
    winners = first_four_winners(expanded, results, [b for _, _, b in games])
    field = build_field(expanded, p, winners)
    assert len(field.teams) == 64 and set(winners.values()) <= set(field.teams)
    assert all(field.is_valid(w) for w in field.simulate(10, np.random.default_rng(0)))
    adv = expanded.simulate(p, n=200)
    assert adv["Champ"].sum() == pytest.approx(1) and adv["R64"].sum() == pytest.approx(64)
    assert (adv["R64"] < 1).sum() == 24


def test_provisional_winners_fill_only_the_unknown_games(season):
    from src.pool.run_bracket import first_four_winners, opening_games
    (s0, a0, b0), (s1, a1, b1), *rest = opening_games(season)
    results = pd.DataFrame({"Season": [2025], "WTeamID": [b1], "LTeamID": [a1]})
    got = first_four_winners(season, results, [b0], favorite=lambda a, b: a)
    assert got == {s0: b0, s1: b1, **{s: a for s, a, _ in rest}}
    with pytest.raises(ValueError, match="--first-four"):
        first_four_winners(season, results, [a0, b0], favorite=lambda a, b: a)


def test_public_picks_typed_wrong_are_caught(field):
    q = pd.DataFrame(np.zeros((64, 6)), index=field.teams, columns=range(1, 7))
    for j, teams in enumerate(slot_teams(field)):
        q.loc[field.teams[teams], field.rounds[j]] = 1 / len(teams)
    shares(field, q)
    team = int(field.teams[0])
    for wrong in (5.0, np.nan):
        bad = q.copy()
        bad.loc[team, 3] = wrong
        with pytest.raises(ValueError, match=f"S16 of .*{team_names()[team]}"):
            shares(field, bad)


def test_opening_round_picks_belong_to_the_winner():
    picks = pd.DataFrame({1: [0.1, 0.2, 0.3], 2: [0.0, 0.1, np.nan]}, index=[11, 21, 22])
    got = credit_opening_winners(picks, [("X16", 11, 12), ("Y16", 21, 22)], {"X16": 12, "Y16": 22})
    assert got[1].to_dict() == pytest.approx({12: 0.1, 22: 0.5})  # alone, or added to the winner's own
    assert got[2].to_dict() == pytest.approx({12: 0.0, 22: 0.1})


def _even_public(field):
    """Shares by strength of seed: consistent, better seeds picked more."""
    s = np.exp(-0.2 * np.repeat(np.arange(32), 2) - 2.0 * np.tile([0, 1], 32))[:, None] * np.ones((1, 7))
    return pd.DataFrame(pick_rates(field, s)[:, 1:], index=field.teams, columns=range(1, 7))


def test_opening_round_loser_may_be_missing_from_the_first_game(field, capsys):
    q = _even_public(field)
    team = int(field.teams[1])
    q.loc[int(field.teams[0]), 1] -= 0.15
    with pytest.raises(ValueError, match="R64 of"):
        shares(field, q)
    got = shares(field, q, opening=[team])
    assert "opening-round loser" in capsys.readouterr().out and got[:2, 1].sum() == pytest.approx(1)


def test_swapped_rows_are_caught(field, season):
    seeds = team_seeds(field, season)
    even = _even_public(field)
    check_typing(field, shares(field, even), seeds)
    j = next(j for j in np.flatnonzero(field.rounds == 1) if {seeds[field.left[j]], seeds[field.right[j]]} == {1, 16})
    pair = [int(field.teams[i]) for i in (field.left[j], field.right[j])]
    rows, column = even.copy(), even.copy()
    rows.loc[pair] = even.loc[pair[::-1]].to_numpy()
    column.loc[pair, 1] = even.loc[pair[::-1], 1].to_numpy()
    with pytest.raises(ValueError, match="is picked over"):
        check_typing(field, shares(field, rows), seeds)
    with pytest.raises(ValueError, match="larger share in R32 than in R64"):
        check_typing(field, shares(field, column), seeds)


def test_template_can_be_filled_in_and_read_back(tmp_path, field, season):
    from src.pool.public_template import template
    from src.pool.run_bracket import first_four_winners, opening_games
    t = template(2025)
    assert len(t) == 64 and (t["OR"] != "").sum() == len(opening_games(season))
    sizes = {"R64": 2, "R32": 4, "S16": 8, "E8": 16, "F4": 32, "FINALS": 64}
    for c, size in sizes.items():
        t[c] = f"{100 / size}%"
    t.to_csv(tmp_path / "picks.csv", index=False)
    weak = {s: b for s, _, b in opening_games(season)}  # rows name the other team of each pair
    q = shares(build_field(season, lambda a, b: 0.5, weak),
               credit_opening_winners(load_public_picks(2025, tmp_path / "picks.csv"), opening_games(season), weak))
    np.testing.assert_allclose(q[:, 1:], [[1 / s for s in sizes.values()]] * 64)
