"""Stage 7 integration contract tests; run with pytest -q.

Uses a mock executor (no Isaac Sim needed). Verifies reward and phase transitions;
NOT a simulation validation or a PPO-training test.
"""
from pathlib import Path
import importlib.util
import sys
import types

import pytest
import torch

# Stubs the MDP implementation if this test is run without repository installed.
# In the repository, import the actual fold_mdp.py from scripts/rl.
ROOT = Path(__file__).resolve().parents[2]
FALLBACK = Path(__file__).resolve().parents[0]
MDP_PATH = (ROOT / "scripts" / "rl" / "fold_mdp.py")
if not MDP_PATH.exists():
    # Tests can also be run next to copied stage-7 files.
    MDP_PATH = FALLBACK / "fold_mdp.py"

def import_from_path(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

mdp = import_from_path("scripts.rl.fold_mdp", MDP_PATH)
bridge_module = import_from_path("hybrid_ppo_bridge_under_test", Path(__file__).resolve().parents[1] / "rl" / "hybrid_ppo_bridge.py")
HybridPPOBridge = bridge_module.HybridPPOBridge


class MockExecutor:
    def __init__(self, n=2):
        self.num_envs = n
        self.device = 'cpu'
        self.physical = True
        self.base = types.SimpleNamespace(physics_dt=0.5)
        self.action = torch.zeros((n, 8))
        self.action[:, 3] = 1.0
        self.action[:, 7] = -1.0
        self.held_vertex = torch.full((n,), -1, dtype=torch.long)
        self.corners_tensor = torch.tensor(
            [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]]
        ).repeat(n, 1, 1)
        self.calls = 0
        self.pick_calls = 0
        self.retreat_calls = 0
        self.correction_flags = []
        self.next_release = torch.zeros(n, dtype=torch.bool)
        self.next_drop = torch.zeros(n, dtype=torch.bool)
        self.next_slip = torch.zeros(n, dtype=torch.bool)
        self.lift_verified = torch.ones(n, dtype=torch.bool)

    def corners(self):
        return self.corners_tensor.clone()

    def tcp(self):
        return torch.zeros((self.num_envs, 3))

    def grasp_target(self, source):
        return self.corners_tensor[torch.arange(self.num_envs), source]

    def grasp_corner(self, source, active=None, pick_xy=None,
                     policy_controls_lift=False, correction=None):
        assert not policy_controls_lift and pick_xy.shape == (self.num_envs, 2)
        self.pick_calls += 1
        self.correction_flags.append(
            correction is not None and bool(correction.any())
        )
        self.held_vertex[active] = source[active]
        return active.clone(), {'mock': True}

    def retreat_after_release(self, active):
        assert bool(active.any())
        assert bool((self.held_vertex[active] == -1).all())
        self.retreat_calls += 1

    def step_policy_action(self, action, active=None):
        assert torch.allclose(action[:, 3:7].norm(dim=1), torch.ones(self.num_envs))
        self.calls += 1
        self.action[active] = action[active]
        released = active & self.next_release
        self.held_vertex[released] = -1
        return {'released': released, 'dropped': active & self.next_drop,
                'slipped': active & self.next_slip, 'lift_verified': self.lift_verified.clone()}


def make_bridge():
    ex = MockExecutor()
    return ex, HybridPPOBridge(ex, [(0, 1), (2, 3)], settle_seconds=1.0, max_low_steps=4)


def valid_action(ex):
    return ex.action.clone()


def test_two_picks_and_two_releases_reach_done():
    ex, b = make_bridge()
    obs, info = b.begin_pick(torch.zeros((2, 2)))
    assert info['pick_initialized'].all()
    assert (b.phase == b.CARRY).all()
    ex.next_release[:] = True
    obs, rew, done, info = b.step_low_level(valid_action(ex))
    assert (b.phase == b.SETTLE).all()
    ex.next_release[:] = False
    # Settling must not require a policy quaternion; all-zero action is allowed.
    obs, rew, done, info = b.step_low_level(torch.zeros((2, 8)))
    assert (b.phase == b.PICK).all() and (b.pair_index == 1).all()
    b.begin_pick(torch.zeros((2, 2)))
    ex.next_release[:] = True
    b.step_low_level(valid_action(ex))
    ex.next_release[:] = False
    obs, rew, done, info = b.step_low_level(torch.zeros((2, 8)))
    assert done.all() and (b.phase == b.DONE).all()
    assert not info['fold_success'].any()  # corners did not actually move
    assert ex.pick_calls == 2


def test_drop_causes_failure():
    ex, b = make_bridge()
    b.begin_pick(torch.zeros((2, 2)))
    ex.next_drop[0] = True
    obs, reward, done, info = b.step_low_level(valid_action(ex))
    assert bool(done[0]) and not bool(done[1])
    assert bool(info['invalid'][0])
    assert reward[0] < reward[1]


def test_timeout_and_input_shape():
    ex, b = make_bridge()
    with pytest.raises(ValueError):
        b.begin_pick(torch.zeros((2, 3)))
    b.begin_pick(torch.zeros((2, 2)))
    with pytest.raises(ValueError):
        b.step_low_level(torch.zeros((2, 7)))
    for _ in range(4):
        obs, reward, done, info = b.step_low_level(valid_action(ex))
    assert done.all() and info['timeout'].all()


def test_success_bonus_on_final_settle_only():
    ex, b = make_bridge()
    b.begin_pick(torch.zeros((2, 2)))
    ex.next_release[:] = True
    b.step_low_level(valid_action(ex))
    ex.next_release[:] = False
    b.step_low_level(torch.zeros((2, 8)))
    b.begin_pick(torch.zeros((2, 2)))
    # Make all paired corners coincide at the end of the second placement.
    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]
    ex.next_release[:] = True
    _, rew1, _, info1 = b.step_low_level(valid_action(ex))
    assert not info1['fold_success'].any()
    ex.next_release[:] = False
    _, rew2, done, info2 = b.step_low_level(torch.zeros((2, 8)))
    assert done.all() and info2['fold_success'].all()
    assert (rew2 >= 9).all()


# Correction-stage tests (no Isaac Sim required).

def make_correction_bridge():
    ex = MockExecutor(n=1)
    bridge = HybridPPOBridge(
        ex, [(0, 1), (2, 3)],
        settle_seconds=0.5,
        final_settle_seconds=1.0,
        max_low_steps=20,
        max_corrections=2,
    )
    return ex, bridge


def complete_placement(ex, bridge):
    assert int(bridge.phase[0]) == bridge.PICK
    bridge.begin_pick(torch.zeros((1, 2)))

    ex.next_release[:] = True
    result = bridge.step_low_level(valid_action(ex))
    ex.next_release[:] = False

    for _ in range(20):
        if int(bridge.phase[0]) != bridge.SETTLE:
            return result
        result = bridge.step_low_level(valid_action(ex))

    raise AssertionError("Settling did not finish")


def test_correction_not_needed():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)

    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

    _, _, done, info = complete_placement(ex, b)

    assert done.all()
    assert info["fold_success"].all()
    assert int(b.correction_count[0]) == 0


def test_correct_worst_pair_and_succeed():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)

    # Pair 1 is folded; pair 0 still has a large error.
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

    _, _, done, info = complete_placement(ex, b)

    assert not done.any()
    assert info["correction_required"].all()
    assert int(b.pair_index[0]) == 0
    assert int(b.correction_count[0]) == 1

    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]

    _, _, done, info = complete_placement(ex, b)

    assert done.all()
    assert info["fold_success"].all()
    assert int(b.initial_pairs_completed[0]) == 2
    assert int(b.correction_count[0]) == 1
    assert ex.pick_calls == 3


def test_maximum_two_corrections():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)
    complete_placement(ex, b)

    assert int(b.correction_count[0]) == 1

    complete_placement(ex, b)

    assert int(b.correction_count[0]) == 2

    _, _, done, info = complete_placement(ex, b)

    assert done.all()
    assert not info["fold_success"].any()
    assert int(b.correction_count[0]) == 2
    assert ex.pick_calls == 4


def test_drop_during_correction():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)
    complete_placement(ex, b)

    b.begin_pick(torch.zeros((1, 2)))
    ex.next_drop[:] = True

    _, _, done, info = b.step_low_level(valid_action(ex))

    assert done.all()
    assert info["invalid"].all()
    assert not info["fold_success"].any()


def test_final_settling_duration():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)
    b.begin_pick(torch.zeros((1, 2)))

    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

    ex.next_release[:] = True
    _, _, done, _ = b.step_low_level(valid_action(ex))
    ex.next_release[:] = False

    assert not done.any()

    required = b.settle_steps + b.final_settle_steps

    for _ in range(required - 1):
        _, _, done, _ = b.step_low_level(valid_action(ex))
        assert not done.any()

    _, _, done, info = b.step_low_level(valid_action(ex))

    assert done.all()
    assert info["fold_success"].all()


def test_retreat_called_once_after_release():
    ex = MockExecutor(n=1)
    b = HybridPPOBridge(
        ex, [(0, 1), (2, 3)],
        settle_seconds=1.0,
        final_settle_seconds=1.0,
        max_corrections=2,
        retreat_after_release=True,
    )

    complete_placement(ex, b)
    assert ex.retreat_calls == 1

    complete_placement(ex, b)
    assert ex.retreat_calls == 2


def test_no_retreat_on_drop():
    ex = MockExecutor(n=1)
    b = HybridPPOBridge(
        ex, [(0, 1), (2, 3)],
        retreat_after_release=True,
    )

    b.begin_pick(torch.zeros((1, 2)))
    ex.next_drop[:] = True

    _, _, done, info = b.step_low_level(valid_action(ex))

    assert done.all()
    assert info["invalid"].all()
    assert ex.retreat_calls == 0


def test_correction_flag_forwarded():
    ex, b = make_correction_bridge()

    complete_placement(ex, b)
    complete_placement(ex, b)
    complete_placement(ex, b)
    complete_placement(ex, b)

    assert ex.correction_flags == [
        False, False, True, True
    ]


def test_no_retreat_without_verified_lift():
    ex = MockExecutor(n=1)
    b = HybridPPOBridge(
        ex, [(0, 1), (2, 3)],
        retreat_after_release=True,
    )

    ex.lift_verified[:] = False

    _, _, done, info = complete_placement(ex, b)

    assert done.all()
    assert info["invalid"].all()
    assert ex.retreat_calls == 0


def make_terminal_bridge():
    ex = MockExecutor(n=1)

    bridge = HybridPPOBridge(
        ex, [(0, 1), (2, 3)],
        settle_seconds=0.5,
        final_settle_seconds=1.0,
        terminal_settle_seconds=1.0,
        max_low_steps=20,
        max_corrections=2,
    )

    return ex, bridge


def test_terminal_settling_delays_success():
    ex, b = make_terminal_bridge()

    complete_placement(ex, b)
    b.begin_pick(torch.zeros((1, 2)))

    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

    ex.next_release[:] = True
    b.step_low_level(valid_action(ex))
    ex.next_release[:] = False

    for _ in range(b.settle_steps + b.final_settle_steps):
        _, _, done, info = b.step_low_level(valid_action(ex))
        assert not done.any()
        assert not info["fold_success"].any()

    assert b.terminal_settling.all()

    for _ in range(b.terminal_settle_steps - 1):
        _, _, done, _ = b.step_low_level(valid_action(ex))
        assert not done.any()

    _, reward, done, info = b.step_low_level(valid_action(ex))

    assert done.all()
    assert info["fold_success"].all()
    assert (reward >= 9).all()


def test_terminal_settling_rechecks_distance():
    ex, b = make_terminal_bridge()

    complete_placement(ex, b)
    b.begin_pick(torch.zeros((1, 2)))

    ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
    ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

    ex.next_release[:] = True
    b.step_low_level(valid_action(ex))
    ex.next_release[:] = False

    for _ in range(b.settle_steps + b.final_settle_steps):
        b.step_low_level(valid_action(ex))

    assert b.terminal_settling.all()

    # The cloth unfolds slightly during terminal settling.
    ex.corners_tensor[:, 1, 0] += 0.1

    for _ in range(b.terminal_settle_steps):
        _, _, done, info = b.step_low_level(valid_action(ex))

    assert done.all()
    assert not info["fold_success"].any()


def test_correction_starts_before_terminal_settling():
    ex, b = make_terminal_bridge()

    complete_placement(ex, b)

    _, _, done, info = complete_placement(ex, b)

    assert not done.any()
    assert info["correction_required"].all()
    assert not b.terminal_settling.any()
    assert int(b.phase[0]) == b.PICK
    assert int(b.correction_count[0]) == 1


def test_skipped_correction_is_not_pick_failure(monkeypatch):
    ex, b = make_terminal_bridge()

    complete_placement(ex, b)
    complete_placement(ex, b)

    assert int(b.phase[0]) == b.PICK
    assert int(b.correction_count[0]) == 1

    def skip_grasp(source, **kwargs):
        assert kwargs["correction"].all()
        assert kwargs["correction_pairs"] == b.pairs
        assert kwargs["correction_threshold"] == b.threshold

        ex.corners_tensor[:, 1] = ex.corners_tensor[:, 0]
        ex.corners_tensor[:, 3] = ex.corners_tensor[:, 2]

        return torch.tensor([False]), {
            "correction_skipped": torch.tensor([True])
        }

    monkeypatch.setattr(ex, "grasp_corner", skip_grasp)

    _, info = b.begin_pick(torch.zeros((1, 2)))

    assert info["correction_skipped"].all()
    assert not info["pick_initialized"].any()
    assert not b.invalid.any()
    assert b.terminal_settling.all()
    assert int(b.phase[0]) == b.SETTLE
    assert int(b.correction_count[0]) == 0

    for _ in range(b.terminal_settle_steps):
        _, reward, done, info = b.step_low_level(
            valid_action(ex)
        )

    assert done.all()
    assert info["fold_success"].all()
    assert not info["invalid"].any()
    assert (reward >= 9).all()


class ScriptedGraspMockExecutor(MockExecutor):

    def __init__(self, outcomes):
        super().__init__(n=1)

        self.outcomes = outcomes
        self.attempts = 0
        self.lift_verified[:] = False

    def grasp_corner(
        self, source, active=None, pick_xy=None,
        policy_controls_lift=False, correction=None,
    ):
        assert not policy_controls_lift

        self.pick_calls += 1
        self.attempts = 0
        success = False

        for outcome in self.outcomes[:2]:
            self.attempts += 1

            if outcome:
                success = True
                break

        self.lift_verified[:] = success

        if success:
            self.held_vertex[active] = source[active]
        else:
            self.held_vertex[active] = -1

        return torch.tensor([success]), {
            "attempts": torch.tensor([self.attempts]),
            "grasp_verified": torch.tensor([success]),
        }


def make_scripted_bridge(outcomes):

    ex = ScriptedGraspMockExecutor(outcomes)

    b = HybridPPOBridge(
        ex,
        [(0, 1), (2, 3)],
        settle_seconds=0.5,
        max_low_steps=20,
    )

    return ex, b


def test_scripted_lift_success_enters_carry():

    ex, b = make_scripted_bridge([True])

    _, info = b.begin_pick(torch.zeros((1, 2)))

    assert info["pick_initialized"].all()
    assert info["grasp_verified"].all()

    assert int(b.phase[0]) == b.CARRY
    assert info["grasp_attempts"].item() == 1
    assert info["grasp_retry_count"].item() == 0

    assert ex.calls == 0
    assert b.low_steps.item() == 0


def test_scripted_retry_success_enters_carry():

    ex, b = make_scripted_bridge([False, True])

    _, info = b.begin_pick(torch.zeros((1, 2)))

    assert info["pick_initialized"].all()
    assert info["grasp_verified"].all()

    assert int(b.phase[0]) == b.CARRY
    assert info["grasp_attempts"].item() == 2
    assert info["grasp_retry_count"].item() == 1
    assert info["total_grasp_retries"].item() == 1

    assert not b.invalid.any()


def test_scripted_retry_does_not_call_low_policy():

    ex, b = make_scripted_bridge([False, True])

    b.begin_pick(torch.zeros((1, 2)))

    assert ex.pick_calls == 1
    assert ex.attempts == 2

    assert ex.calls == 0
    assert b.low_steps.item() == 0
    assert b.pair_index.item() == 0


def test_scripted_retry_failure_ends_episode():

    ex, b = make_scripted_bridge([False, False])

    _, info = b.begin_pick(torch.zeros((1, 2)))

    assert not info["pick_initialized"].any()
    assert not info["grasp_verified"].any()

    assert int(b.phase[0]) == b.DONE
    assert b.invalid.all()

    assert info["grasp_attempts"].item() == 2
    assert info["grasp_retry_count"].item() == 1
    assert ex.calls == 0


def test_scripted_retry_limit():

    ex, b = make_scripted_bridge([False, False, True])

    _, info = b.begin_pick(torch.zeros((1, 2)))

    assert ex.attempts == 2
    assert not info["pick_initialized"].any()
    assert int(b.phase[0]) == b.DONE


def test_drop_after_verified_lift_ends_episode():

    ex, b = make_scripted_bridge([True])

    b.begin_pick(torch.zeros((1, 2)))

    ex.next_drop[:] = True

    _, reward, done, info = b.step_low_level(
        valid_action(ex)
    )

    assert done.all()
    assert info["invalid"].all()
    assert ex.attempts == 1
    assert b.total_grasp_retries.item() == 0

    assert reward.item() < 0


def test_slip_penalty_without_termination():

    ex, b = make_bridge()
    b.begin_pick(torch.zeros((2, 2)))

    ex.next_slip[0] = True

    _, reward, done, info = b.step_low_level(valid_action(ex))

    assert not done.any()
    assert not b.invalid.any()
    assert (b.phase == b.CARRY).all()

    assert info["slip_event"][0]
    assert not info["slip_event"][1]

    torch.testing.assert_close(
        reward[0] - reward[1],
        torch.tensor(mdp.DROP_PENALTY),
    )

    _, reward, done, info = b.step_low_level(valid_action(ex))

    assert not done.any()
    assert not info["slip_event"].any()

    torch.testing.assert_close(reward[0], reward[1])


def test_slip_allows_successful_fold_and_retreat():

    ex = MockExecutor(n=1)

    b = HybridPPOBridge(
        ex,
        [(0, 1), (2, 3)],
        settle_seconds=0.5,
        max_low_steps=20,
        retreat_after_release=True,
    )

    for pair in range(2):

        b.begin_pick(torch.zeros((1, 2)))

        ex.next_slip[:] = True

        _, reward, done, info = b.step_low_level(valid_action(ex))

        assert info["slip_event"].all()
        assert not done.any()
        assert not b.invalid.any()

        src, dst = b.pairs[pair]
        ex.corners_tensor[:, dst] = ex.corners_tensor[:, src]

        ex.next_release[:] = True
        _, reward, done, info = b.step_low_level(valid_action(ex))

        ex.next_release[:] = False
        ex.next_slip[:] = False

        for _ in range(10):
            if int(b.phase[0]) != b.SETTLE:
                break

            _, reward, done, info = b.step_low_level(valid_action(ex))

    assert int(b.phase[0]) == b.DONE
    assert not b.invalid.any()
    assert info["fold_success"].all()
    assert ex.retreat_calls == 2


def test_drop_after_slip_remains_terminal():

    ex, b = make_bridge()
    b.begin_pick(torch.zeros((2, 2)))

    ex.next_slip[0] = True
    b.step_low_level(valid_action(ex))

    ex.next_drop[0] = True

    _, reward, done, info = b.step_low_level(valid_action(ex))

    assert done[0]
    assert b.invalid[0]

    assert not done[1]
    assert not b.invalid[1]

    assert reward[0] < reward[1]


def test_repick_keeps_pick_phase_within_budget():
    ex = ScriptedGraspMockExecutor([False, False, False, False, True])
    b = HybridPPOBridge(ex, [(0, 1), (2, 3)], settle_seconds=0.5,
                        max_low_steps=20, max_repicks=1)

    _, info = b.begin_pick(torch.zeros((1, 2)))
    assert info["repick"].all() and info["repick_count"].item() == 1
    assert int(b.phase[0]) == b.PICK and not b.invalid.any()

    # Budget used up: the next failed pick ends the episode as before.
    _, info = b.begin_pick(torch.zeros((1, 2)))
    assert not info["repick"].any()
    assert int(b.phase[0]) == b.DONE and b.invalid.all()


def test_success_bonus_is_configurable():
    corners = torch.zeros((1, 4, 3))
    success = torch.tensor([True])
    none = torch.tensor([False])
    terms = mdp.fold_reward_terms(corners, corners, [(0, 1), (2, 3)], success, none,
                                  success_bonus=25.0)
    assert terms["success"].item() == 25.0
    reward = mdp.fold_reward(corners, corners, [(0, 1), (2, 3)], success, none)
    assert reward.item() == pytest.approx(mdp.SUCCESS_BONUS + mdp.STEP_PENALTY)
