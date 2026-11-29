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
    namespace = {'torch': torch, 'np': np}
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
    assert len(low) == 2 and all(len(ep) == 1 for ep in low)
    assert [ep[0].reward for ep in low] == [5., 5.]
    assert all(ep[-1].done for ep in low)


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
    assert len(low) == 3

    assert [x.done for x in high[0]] == [
        False, False, True
    ]

    assert [x.reward for x in high[0]] == [
        5.0, 5.0, 5.0
    ]

    assert all(ep[-1].done for ep in low)

    assert [sum(x.reward for x in ep) for ep in low] == [
        5.0, 5.0, 5.0
    ]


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

    assert len(low) == 2
    assert bridge.low_ticks == 2

    assert [x.reward for x in high[0]] == [
        5.0, 5.0, 10.0
    ]

    assert [x.done for x in high[0]] == [
        False, False, True
    ]

    assert [sum(x.reward for x in ep) for ep in low] == [
        5.0, 5.0
    ]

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


class RetryFakeBridge(FakeBridge):

    def __init__(self):
        super().__init__()
        self.retried = False
        self.pick_calls = 0

    def begin_pick(self, xy):
        self.pick_calls += 1
        return super().begin_pick(xy)

    def step_low_level(self, action):

        if self.phase[0] == self.CARRY and not self.retried:

            self.retried = True
            self.low_ticks += 1

            return None, torch.tensor([-1.0]), None, {
                "grasp_retry": torch.tensor([True]),
                "lift_failed": torch.tensor([True]),
                "status": {
                    "slipped": torch.tensor([False]),
                    "dropped": torch.tensor([False]),
                    "lift_verified": torch.tensor([False]),
                },
                "timeout": torch.tensor([False]),
                "released": torch.tensor([False]),
                "invalid": torch.tensor([False]),
            }

        return super().step_low_level(action)


def test_retry_splits_low_trajectory_not_high_option(monkeypatch):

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

    bridge = RetryFakeBridge()

    high, low = fn(
        bridge,
        FakeModel(2),
        FakeModel(8),
        "physical",
        (np.zeros(8), np.ones(8)),
        max_iterations=20,
    )

    assert bridge.retried
    assert bridge.pick_calls == 2

    assert len(high) == 1
    assert len(high[0]) == 2
    assert len(low) == 3

    assert [x.reward for x in high[0]] == [
        4.0, 5.0
    ]

    assert [x.done for x in high[0]] == [
        False, True
    ]

    assert [sum(x.reward for x in ep) for ep in low] == [
        -1.0, 5.0, 5.0
    ]

    assert all(ep[-1].done for ep in low)

    assert sum(len(ep) for ep in low) == bridge.low_ticks

    assert sum(
        event["event"] == "grasp_retry"
        for event in bridge.rollout_events
    ) == 1
