"""Isaac-free test for the new run_policy.py rollout collector.

Run after placing modified run_policy.py in scripts/learning/.
"""
import ast
from dataclasses import dataclass
from pathlib import Path
import sys
import types

import numpy as np
import torch


def load_collector():
    source = Path(__file__).with_name('run_policy.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'collect_ppo_episode')
    namespace = {'torch': torch, 'np': np, 'PICK_FAIL_PENALTY': -5.0}
    exec(compile(ast.Module(body=[func], type_ignores=[]), '<collector>', 'exec'), namespace)
    return namespace['collect_ppo_episode']


@dataclass
class T:
    observation: object
    action: object
    log_prob: float
    value: float
    reward: float
    done: bool
    critic_obs: object = None


def fake_sample(model, observation):
    return np.zeros(model.action_size, np.float32), 0.0, -0.5


class FakeExecutor:
    action = torch.zeros((1, 8))


class FakeBridge:
    PICK, CARRY, SETTLE, DONE = 0, 1, 2, 3
    device = 'cpu'

    def __init__(self, failed=False):
        self.ex = FakeExecutor()
        self.phase = torch.tensor([self.PICK])
        self.pair_index = torch.tensor([0])
        self.low_ticks = 0
        self.failed = failed

    def begin_pick(self, xy):
        if self.failed:
            self.phase[0] = self.DONE
            return None, {'pick_initialized': torch.tensor([False])}
        self.phase[0] = self.CARRY
        return None, {'pick_initialized': torch.tensor([True])}

    def step_low_level(self, action):
        info = {
            "status": {
                "slipped": torch.tensor([False]),
                "dropped": torch.tensor([False]),
                "lift_verified": torch.tensor([True]),
            },
            "timeout": torch.tensor([False]),
            "released": torch.tensor([self.phase[0] == self.CARRY]),
            "invalid": torch.tensor([False]),
        }

        if self.phase[0] == self.CARRY:
            self.low_ticks += 1
            self.phase[0] = self.SETTLE
            return None, torch.tensor([2.0]), None, info
        if self.phase[0] == self.SETTLE:
            self.phase[0] = self.PICK if self.pair_index[0] == 0 else self.DONE
            self.pair_index[0] = 1
            return None, torch.tensor([3.0]), None, info
        raise AssertionError('unexpected phase')


class FakeModel:
    def __init__(self, size):
        self.action_size = size


def setup_modules(monkeypatch):
    root = types.ModuleType('scripts')
    rl = types.ModuleType('scripts.rl')
    update = types.ModuleType('scripts.rl.ppo_policy_update')
    update.PPOTransition = T
    update.sample_action = fake_sample
    monkeypatch.setitem(sys.modules, 'scripts', root)
    monkeypatch.setitem(sys.modules, 'scripts.rl', rl)
    monkeypatch.setitem(sys.modules, 'scripts.rl.ppo_policy_update', update)


def test_two_options_collect_settling_rewards_and_done(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()
    fn.__globals__['policy_observation'] = lambda b, m, level: np.zeros(33 if level == 'high' else 29)
    fn.__globals__['decode_action'] = lambda raw: np.array([0.5, 0.1])
    fn.__globals__['decode_low_action'] = lambda raw, lo, hi: np.ones(8)
    high, low = fn(FakeBridge(), FakeModel(2), FakeModel(8), 'physical',
                   (np.zeros(8), np.ones(8)), max_iterations=12)
    assert len(high) == 1 and len(high[0]) == 2
    assert [x.reward for x in high[0]] == [5., 5.]
    assert [x.done for x in high[0]] == [False, True]
    # Both carries form one low trajectory, so the first carry's return
    # includes the final fold result.
    assert len(low) == 1 and len(low[0]) == 2
    assert [x.reward for x in low[0]] == [5., 5.]
    assert [x.done for x in low[0]] == [False, True]


def test_failed_pick_without_low_samples_is_not_updated(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()
    fn.__globals__['policy_observation'] = lambda b, m, level: np.zeros(33)
    fn.__globals__['decode_action'] = lambda raw: np.array([0.5, 0.1])
    import pytest
    with pytest.raises(RuntimeError, match='No low-level samples'):
        fn(FakeBridge(failed=True), FakeModel(2), FakeModel(8), 'physical',
           (np.zeros(8), np.ones(8)), max_iterations=12)


class CorrectionFakeBridge(FakeBridge):
    def __init__(self):
        super().__init__()
        self.completed_options = 0
        self.pick_order = []

    def begin_pick(self, xy):
        self.pick_order.append(int(self.pair_index[0]))
        return super().begin_pick(xy)

    def step_low_level(self, action):
        previous_phase = int(self.phase[0])
        result = super().step_low_level(action)

        if previous_phase == self.SETTLE:
            self.completed_options += 1

            if self.completed_options == 2:
                self.phase[0] = self.PICK
                self.pair_index[0] = 0

            elif self.completed_options == 3:
                self.phase[0] = self.DONE

        return result


def test_correction_rollout(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()

    fn.__globals__["policy_observation"] = (
        lambda b, m, level:
        np.zeros(33 if level == "high" else 29)
    )

    fn.__globals__["decode_action"] = (
        lambda raw: np.array([0.5, 0.1])
    )

    fn.__globals__["decode_low_action"] = (
        lambda raw, lo, hi: np.ones(8)
    )

    bridge = CorrectionFakeBridge()

    high, low = fn(
        bridge,
        FakeModel(2),
        FakeModel(8),
        "physical",
        (np.zeros(8), np.ones(8)),
        max_iterations=20,
    )

    assert bridge.pick_order == [0, 1, 0]

    assert len(high) == 1
    assert len(high[0]) == 3
    assert len(low) == 1 and len(low[0]) == 3

    assert [x.done for x in high[0]] == [
        False, False, True
    ]

    assert [x.reward for x in high[0]] == [
        5.0, 5.0, 5.0
    ]

    assert all(ep[-1].done for ep in low)

    assert [x.reward for x in low[0]] == [5.0, 5.0, 5.0]
    assert [x.done for x in low[0]] == [False, False, True]


class SkippedCorrectionFakeBridge(CorrectionFakeBridge):

    def __init__(self):
        super().__init__()

        self.terminal_settling = torch.tensor([False])
        self.skipped = False

    def begin_pick(self, xy):

        if self.completed_options == 2:

            self.pick_order.append(int(self.pair_index[0]))

            self.skipped = True
            self.phase[0] = self.SETTLE
            self.terminal_settling[0] = True

            return None, {
                "pick_initialized": torch.tensor([False]),
                "correction_skipped": torch.tensor([True]),
            }

        return super().begin_pick(xy)

    def step_low_level(self, action):

        if self.skipped:

            assert int(self.phase[0]) == self.SETTLE
            assert self.terminal_settling[0]

            self.phase[0] = self.DONE
            self.terminal_settling[0] = False

            return None, torch.tensor([10.0]), None, {
                "status": {
                    "slipped": torch.tensor([False]),
                    "dropped": torch.tensor([False]),
                    "lift_verified": torch.tensor([True]),
                },
                "timeout": torch.tensor([False]),
                "released": torch.tensor([False]),
                "invalid": torch.tensor([False]),
            }

        return super().step_low_level(action)


def test_skipped_correction_has_no_low_level_samples(monkeypatch):

    setup_modules(monkeypatch)

    fn = load_collector()

    fn.__globals__["policy_observation"] = (
        lambda b, m, level:
        np.zeros(33 if level == "high" else 29)
    )

    fn.__globals__["decode_action"] = (
        lambda raw: np.array([0.5, 0.1])
    )

    fn.__globals__["decode_low_action"] = (
        lambda raw, lo, hi: np.ones(8)
    )

    bridge = SkippedCorrectionFakeBridge()

    high, low = fn(
        bridge,
        FakeModel(2),
        FakeModel(8),
        "physical",
        (np.zeros(8), np.ones(8)),
        max_iterations=20,
    )

    assert bridge.skipped
    assert bridge.pick_order == [0, 1, 0]

    assert len(high) == 1
    assert len(high[0]) == 3

    assert len(low) == 1 and len(low[0]) == 2
    assert bridge.low_ticks == 2

    assert [x.reward for x in high[0]] == [
        5.0, 5.0, 10.0
    ]

    assert [x.done for x in high[0]] == [
        False, False, True
    ]

    # Terminal settling after a skipped correction now also reaches the
    # last real low-level action.
    assert [x.reward for x in low[0]] == [5.0, 15.0]

    assert all(ep[-1].done for ep in low)

    skipped_events = [
        event for event in bridge.rollout_events
        if event["event"] == "correction_skipped"
    ]

    assert len(skipped_events) == 1

    failed_picks = [
        event for event in bridge.rollout_events
        if event["event"] == "pick"
        and not event["initialized"]
    ]

    assert len(failed_picks) == 0


class ScriptedRetryFakeBridge(FakeBridge):

    def __init__(self):
        super().__init__()
        self.pick_calls = 0

    def begin_pick(self, xy):
        self.pick_calls += 1

        obs, info = super().begin_pick(xy)

        attempts = 2 if self.pick_calls == 1 else 1

        info["grasp_attempts"] = torch.tensor([attempts])
        info["grasp_retry_count"] = torch.tensor([attempts - 1])
        info["grasp_verified"] = torch.tensor([True])

        return obs, info


def test_scripted_retry_creates_no_extra_low_trajectory(monkeypatch):

    setup_modules(monkeypatch)

    fn = load_collector()

    fn.__globals__["policy_observation"] = (
        lambda b, m, level:
        np.zeros(33 if level == "high" else 29)
    )

    fn.__globals__["decode_action"] = (
        lambda raw: np.array([0.5, 0.1])
    )

    fn.__globals__["decode_low_action"] = (
        lambda raw, lo, hi: np.ones(8)
    )

    bridge = ScriptedRetryFakeBridge()

    high, low = fn(
        bridge,
        FakeModel(2),
        FakeModel(8),
        "physical",
        (np.zeros(8), np.ones(8)),
        max_iterations=20,
    )

    assert bridge.pick_calls == 2

    assert len(high) == 1
    assert len(high[0]) == 2
    assert len(low) == 1 and len(low[0]) == 2

    assert [x.reward for x in high[0]] == [5.0, 5.0]

    assert [x.done for x in high[0]] == [False, True]

    assert [x.reward for x in low[0]] == [5.0, 5.0]

    assert all(ep[-1].done for ep in low)
    assert sum(len(ep) for ep in low) == bridge.low_ticks

    picks = [
        event for event in bridge.rollout_events
        if event["event"] == "pick"
    ]

    assert len(picks) == 2
    assert picks[0]["grasp_attempts"] == 2
    assert picks[0]["grasp_retry_count"] == 1
    assert picks[1]["grasp_attempts"] == 1


def test_four_dimensional_rollout(monkeypatch):
    from scripts.learning.policy_contract import decode_low_policy_action

    setup_modules(monkeypatch)
    fn = load_collector()

    quaternions = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32),
    ]

    commands = []

    class FourDimensionalBridge(FakeBridge):
        def step_low_level(self, action):
            if self.phase[0] == self.CARRY:
                commands.append(action.detach().cpu().numpy().copy())

            return super().step_low_level(action)

    def observation(bridge, mode, level):
        if level == "high":
            return np.zeros(33, dtype=np.float32)

        obs = np.zeros(29, dtype=np.float32)
        obs[18:22] = quaternions[int(bridge.pair_index[0])]
        return obs

    fn.__globals__["policy_observation"] = observation
    fn.__globals__["decode_action"] = lambda raw: np.array([0.5, 0.1])
    fn.__globals__["decode_low_policy_action"] = decode_low_policy_action

    high, low = fn(
        FourDimensionalBridge(),
        FakeModel(2),
        FakeModel(4),
        "physical",
        (
            np.full(4, -1, dtype=np.float32),
            np.full(4, 1, dtype=np.float32),
        ),
        max_iterations=12,
    )

    assert len(low) == 1 and len(low[0]) == 2
    assert len(commands) == 2

    for i, transition in enumerate(low[0]):
        assert transition.action.shape == (4,)
        assert commands[i].shape == (1, 8)

        np.testing.assert_allclose(
            commands[i][0, 3:7],
            quaternions[i],
            atol=1e-6,
        )


def test_shared_policy_inputs_are_stored(monkeypatch):
    """BC v5 style: the models see encoded features, and PPO must store those."""
    setup_modules(monkeypatch)
    fn = load_collector()
    seen = {"high": [], "low": []}

    def sample(model, observation):
        seen["high" if model.action_size == 2 else "low"].append(np.asarray(observation).shape)
        return np.zeros(model.action_size, np.float32), 0.0, -0.5

    sys.modules['scripts.rl.ppo_policy_update'].sample_action = sample

    class PairsBridge(FakeBridge):
        pairs = [(1, 0), (2, 3)]

    fn.__globals__["policy_observation"] = (
        lambda b, m, level: np.zeros(33 if level == "high" else 29, np.float32))
    fn.__globals__["high_policy_input"] = (
        lambda obs: (np.ones(15, np.float32), lambda raw: np.array([0.5, 0.1])))
    fn.__globals__["low_policy_input"] = (
        lambda obs, quat, lo, hi, pairs: (np.ones(25, np.float32), lambda raw: np.ones(8, np.float32),
                                          obs[18:22].copy()))
    high, low = fn(PairsBridge(), FakeModel(2), FakeModel(4), 'physical',
                   (np.zeros(4), np.ones(4)), max_iterations=12)
    assert seen == {"high": [(15,), (15,)], "low": [(25,), (25,)]}
    assert all(t.observation.shape == (15,) for t in high[0])
    assert all(t.observation.shape == (25,) for ep in low for t in ep)


def test_failed_pick_uses_pick_fail_penalty(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()
    fn.__globals__['policy_observation'] = lambda b, m, level: np.zeros(33)
    fn.__globals__['decode_action'] = lambda raw: np.array([0.5, 0.1])
    high, low = fn(FakeBridge(failed=True), FakeModel(2), FakeModel(8), 'physical',
                   (np.zeros(8), np.ones(8)), max_iterations=12, allow_empty_low=True)
    assert low == [] and high[0][-1].reward == -5.0 and high[0][-1].done


class SlowCarryBridge(FakeBridge):
    """Each carry lasts 5 physics steps before release."""

    def step_low_level(self, action):
        if self.phase[0] == self.CARRY:
            self.carry_ticks = getattr(self, 'carry_ticks', 0) + 1
            self.actions = getattr(self, 'actions', []) + [action]
            if self.carry_ticks % 5:
                info = {"status": {"slipped": torch.tensor([False]), "dropped": torch.tensor([False]),
                                   "lift_verified": torch.tensor([True])},
                        "timeout": torch.tensor([False]), "released": torch.tensor([False]),
                        "invalid": torch.tensor([False])}
                return None, torch.tensor([1.0]), None, info
        return super().step_low_level(action)


def test_action_repeat_holds_decisions_and_sums_rewards(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()
    fn.__globals__['policy_observation'] = lambda b, m, level: np.zeros(33 if level == 'high' else 29)
    fn.__globals__['decode_action'] = lambda raw: np.array([0.5, 0.1])
    # Each step decodes against the current state: the command changes even while held.
    decoded = []
    def decode(raw, lo, hi):
        decoded.append(np.asarray(raw).copy())
        return np.full(8, float(len(decoded)))
    fn.__globals__['decode_low_action'] = decode
    fn.__globals__['ACTION_REPEAT'] = {'k': 2}
    bridge = SlowCarryBridge()
    high, low = fn(bridge, FakeModel(2), FakeModel(8), 'physical',
                   (np.zeros(8), np.ones(8)), max_iterations=40)
    # 5 steps per carry, decisions every 2 steps -> 3 decisions per carry.
    assert len(low) == 1 and len(low[0]) == 6
    # Per carry: 1+1 | 1+1 | 2 (release) + 3 (settle)
    assert [x.reward for x in low[0]] == [2., 2., 5.] * 2
    assert sum(x.reward for x in low[0]) == sum(x.reward for x in high[0])
    assert len(bridge.actions) == 10
    # Held steps re-decode the held policy output instead of repeating the old command.
    assert len(decoded) == 10
    assert len({float(a[0, 0]) for a in bridge.actions}) == 10
    assert np.array_equal(decoded[0], decoded[1]) and np.array_equal(decoded[2], decoded[3])


class RepickBridge(FakeBridge):
    """First pick fails but the bridge allows a repick (phase stays PICK)."""

    def begin_pick(self, xy):
        if not getattr(self, 'failed_once', False):
            self.failed_once = True
            return None, {'pick_initialized': torch.tensor([False])}
        return super().begin_pick(xy)


def test_repick_continues_episode_with_penalized_option(monkeypatch):
    setup_modules(monkeypatch)
    fn = load_collector()
    fn.__globals__['policy_observation'] = lambda b, m, level: np.zeros(33 if level == 'high' else 29)
    fn.__globals__['decode_action'] = lambda raw: np.array([0.5, 0.1])
    fn.__globals__['decode_low_action'] = lambda raw, lo, hi: np.ones(8)
    high, low = fn(RepickBridge(), FakeModel(2), FakeModel(8), 'physical',
                   (np.zeros(8), np.ones(8)), max_iterations=20)
    options = high[0]
    # failed option (penalty only, not terminal) + the two normal options
    assert len(options) == 3
    assert options[0].reward == -5.0 and not options[0].done
    assert options[-1].done
    assert len(low) == 1 and low[0][-1].done
