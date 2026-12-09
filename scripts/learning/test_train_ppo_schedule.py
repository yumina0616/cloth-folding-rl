"""Seed planning, failure pool and best-checkpoint ordering of train_ppo_multi (no Isaac)."""
import pytest

pytest.importorskip("stable_baselines3")
from scripts.learning.train_ppo_multi import eval_key, plan_round_seeds, update_failed_pool


def test_no_replay_matches_old_seed_grid():
    seeds = plan_round_seeds(2, 4, 3000, 0.0, {3001, 3002})
    assert seeds == [(3008, False), (3009, False), (3010, False), (3011, False)]


def test_replay_swaps_fresh_seeds_and_is_deterministic():
    pool = {3001, 3005, 3007}
    a = plan_round_seeds(3, 8, 3000, 0.25, pool)
    b = plan_round_seeds(3, 8, 3000, 0.25, pool)
    assert a == b and len(a) == 8
    replay = [s for s, r in a if r]
    assert len(replay) == 2 and set(replay) <= pool
    assert [s for s, r in a if not r] == list(range(3024, 3030))


def test_replay_limited_by_pool():
    seeds = plan_round_seeds(1, 8, 3000, 0.5, {3000})
    assert sum(r for _, r in seeds) == 1 and len(seeds) == 8


def test_failed_pool_uses_latest_outcome():
    pool = set()
    update_failed_pool(pool, [{"seed": 1, "metrics": {"success": False}},
                              {"seed": 2, "metrics": {"success": True}}])
    assert pool == {1}
    update_failed_pool(pool, [{"seed": 1, "metrics": {"success": True}}])
    assert pool == set()


def test_eval_key_prefers_success_then_distance():
    a = {"success_count": 20, "mean_corner_distance_m": 0.03}
    b = {"success_count": 20, "mean_corner_distance_m": 0.02}
    c = {"success_count": 21, "mean_corner_distance_m": 0.05}
    assert eval_key(b) > eval_key(a) and eval_key(c) > eval_key(b)
