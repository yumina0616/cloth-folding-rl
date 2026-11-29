import numpy as np
import pytest
import torch

from scripts.diffusion.diffusion_episode import (
    run_diffusion_episode,
)


class FakeExecutor:

    def __init__(self):
        self.action = torch.tensor([
            [.4, 0., .2, 1., 0., 0., 0., -1.]
        ])

        self._corners = torch.tensor([[
            [.3, -.1, .01],
            [.3, .1, .01],
            [.6, -.1, .01],
            [.6, .1, .01],
        ]])

    def corners(self):
        return self._corners.clone()

    def grasp_target(self, source):
        return self._corners[0, source].clone()


class FakeHighPolicy:

    def __init__(self):
        self.calls = 0

    def predict(self, obs, deterministic=True):
        assert obs.shape == (33,)
        assert deterministic

        self.calls += 1

        return np.zeros(2, dtype=np.float32), None


class FakeDiffusionAgent:

    def __init__(self):
        self.calls = 0
        self.reset_count = 0
        self.plan_count = 0
        self.remaining_actions = 0

    def reset(self):
        self.reset_count += 1
        self.plan_count = 0
        self.remaining_actions = 0

    def predict_command(self, obs):
        assert obs.shape == (29,)

        self.calls += 1

        if self.remaining_actions == 0:
            self.plan_count += 1
            self.remaining_actions = 8

        self.remaining_actions -= 1

        return np.array([
            .4, 0., .2, 1., 0., 0., 0., 1.
        ], dtype=np.float32)


class FakeBridge:

    PICK = 0
    CARRY = 1
    SETTLE = 2
    DONE = 3

    def __init__(
        self,
        *,
        correction=False,
        pick_failure=False,
        timeout=False,
    ):
        self.n = 1
        self.device = "cpu"
        self.ex = FakeExecutor()
        self.pairs = [(0, 1), (2, 3)]
        self.threshold = .05

        self.phase = torch.tensor([self.PICK])
        self.pair_index = torch.tensor([0])
        self.low_steps = torch.tensor([0])

        self.invalid = torch.tensor([False])

        self.initial_pairs_completed = torch.tensor([0])
        self.correction_count = torch.tensor([0])

        self.correction = correction
        self.pick_failure = pick_failure
        self.timeout = timeout

        self.pick_calls = 0
        self.carry_calls = 0
        self.settle_calls = 0
        self.picked_pairs = []

    def observation(self):
        corners = self.ex.corners()

        distances = torch.stack([
            torch.linalg.vector_norm(
                corners[0, src] - corners[0, dst]
            )
            for src, dst in self.pairs
        ]).unsqueeze(0)

        return {
            "corners_w": corners,
            "tcp_w": self.ex.action[:, :3],
            "ik_action_root": self.ex.action.clone(),
            "pair_index": self.pair_index.clone(),
            "correction": (self.correction_count > 0).clone(),
            "grasping": self.phase == self.CARRY,
            "pair_distances_m": distances,
        }

    def begin_pick(self, pick_xy):
        assert pick_xy.shape == (1, 2)

        self.pick_calls += 1
        self.picked_pairs.append(
            int(self.pair_index[0])
        )

        self.low_steps.zero_()

        if self.pick_failure:
            self.phase[0] = self.DONE
            self.invalid[0] = True
        else:
            self.phase[0] = self.CARRY

        return self.observation(), {
            "pick_initialized": torch.tensor([
                not self.pick_failure
            ]),
        }

    def step_low_level(self, action):
        released = False
        success = False
        timeout = False

        assert action.shape == (1, 8)

        if int(self.phase[0]) == self.CARRY:

            self.carry_calls += 1
            self.low_steps += 1

            if self.timeout:
                timeout = True
                self.invalid[0] = True
                self.phase[0] = self.DONE

            else:
                assert action[0, 7] == 1

                released = True

                self.ex.action = action.clone()
                self.phase[0] = self.SETTLE

        elif int(self.phase[0]) == self.SETTLE:

            self.settle_calls += 1

            torch.testing.assert_close(
                action, self.ex.action
            )

            src, dst = self.pairs[
                int(self.pair_index[0])
            ]

            self.ex._corners[0, src] = (
                self.ex._corners[0, dst]
            )

            if self.initial_pairs_completed[0] < 2:
                self.initial_pairs_completed += 1

            if self.initial_pairs_completed[0] == 1:

                self.pair_index[0] = 1
                self.phase[0] = self.PICK

            elif (
                self.correction
                and self.correction_count[0] == 0
            ):
                self.ex._corners[0, 0, 1] -= .1

                self.pair_index[0] = 0
                self.correction_count += 1
                self.phase[0] = self.PICK

            else:
                self.phase[0] = self.DONE
                success = True

        return (
            self.observation(),
            torch.tensor([1.0]),
            self.phase == self.DONE,
            {
                "phase": self.phase.clone(),
                "pair_index": self.pair_index.clone(),
                "released": torch.tensor([released]),
                "fold_success": torch.tensor([success]),
                "invalid": self.invalid.clone(),
                "timeout": torch.tensor([timeout]),
                "status": {
                    "dropped": torch.tensor([False]),
                    "slipped": torch.tensor([False]),
                    "lift_verified": torch.tensor([True]),
                },
            },
        )


def test_two_initial_folds():

    bridge = FakeBridge()
    high = FakeHighPolicy()
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge, high, agent,
        max_iterations=20,
    )

    assert result["completed"]
    assert result["success"]
    assert high.calls == 2
    assert agent.calls == 2

    assert bridge.picked_pairs == [0, 1]

    assert bridge.settle_calls == 2
    assert result["total_low_steps"] == 2
    assert result["diffusion_plans"] == 2


def test_correction_requires_fresh_plan():

    bridge = FakeBridge(correction=True)

    high = FakeHighPolicy()
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge, high, agent,
        max_iterations=20,
    )

    assert result["success"]
    assert result["correction_count"] == 1

    assert bridge.picked_pairs == [0, 1, 0]

    assert high.calls == 3
    assert agent.calls == 3
    assert result["diffusion_plans"] == 3


def test_release_discards_queued_actions():

    bridge = FakeBridge()
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge,
        FakeHighPolicy(),
        agent,
        max_iterations=20,
    )

    assert result["success"]
    assert agent.remaining_actions == 0

    # Each new carry must generate a fresh plan.
    assert result["diffusion_plans"] == 2


def test_failed_pick_does_not_call_diffusion():

    bridge = FakeBridge(pick_failure=True)
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge,
        FakeHighPolicy(),
        agent,
        max_iterations=20,
    )

    assert not result["success"]
    assert result["invalid"]
    assert agent.calls == 0


def test_timeout_marks_failure():

    bridge = FakeBridge(timeout=True)
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge,
        FakeHighPolicy(),
        agent,
        max_iterations=20,
    )

    assert not result["success"]
    assert result["invalid"]
    assert agent.remaining_actions == 0

    assert any(
        event.get("timeout", False)
        for event in result["transitions"]
    )


def test_iteration_limit():

    with pytest.raises(
        RuntimeError,
        match="max_iterations",
    ):
        run_diffusion_episode(
            FakeBridge(),
            FakeHighPolicy(),
            FakeDiffusionAgent(),
            max_iterations=1,
        )


class ScriptedRetryFakeBridge(FakeBridge):

    def __init__(self, agent):
        super().__init__()
        self.agent = agent

    def begin_pick(self, pick_xy):
        calls_before = self.agent.calls

        obs, info = super().begin_pick(pick_xy)

        attempts = 2 if self.pick_calls == 1 else 1

        info["grasp_attempts"] = torch.tensor([attempts])
        info["grasp_retry_count"] = torch.tensor([attempts - 1])
        info["grasp_verified"] = torch.tensor([True])

        assert self.agent.calls == calls_before
        assert self.agent.remaining_actions == 0

        return obs, info


def test_scripted_regrasp_before_diffusion():

    high = FakeHighPolicy()
    agent = FakeDiffusionAgent()
    bridge = ScriptedRetryFakeBridge(agent)

    result = run_diffusion_episode(
        bridge, high, agent,
        max_iterations=20,
    )

    assert result["success"]

    assert high.calls == 2
    assert bridge.pick_calls == 2
    assert agent.calls == 2

    assert result["total_low_steps"] == 2
    assert result["diffusion_plans"] == 2

    assert agent.remaining_actions == 0

    picks = [
        event for event in result["transitions"]
        if event["event"] == "pick"
    ]

    assert len(picks) == 2
    assert picks[0]["grasp_attempts"] == 2
    assert picks[0]["grasp_retry_count"] == 1
    assert picks[0]["grasp_verified"]

    assert picks[1]["grasp_attempts"] == 1
    assert picks[1]["grasp_retry_count"] == 0

    assert not any(
        event["event"] == "lift_failure"
        for event in result["transitions"]
    )


class SkippedCorrectionFakeBridge(FakeBridge):

    def __init__(self):
        super().__init__(correction=True)
        self.skipped = False

    def begin_pick(self, pick_xy):

        if self.correction_count.item() > 0:

            self.skipped = True
            self.pick_calls += 1

            self.picked_pairs.append(
                int(self.pair_index[0])
            )

            for src, dst in self.pairs:
                self.ex._corners[0, src] = (
                    self.ex._corners[0, dst]
                )

            self.phase[0] = self.SETTLE

            return self.observation(), {
                "pick_initialized": torch.tensor([False]),
                "correction_skipped": torch.tensor([True]),
            }

        return super().begin_pick(pick_xy)


def test_skipped_correction_does_not_generate_actions():

    bridge = SkippedCorrectionFakeBridge()
    high = FakeHighPolicy()
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge, high, agent,
        max_iterations=20,
    )

    assert result["success"]
    assert not result["invalid"]
    assert bridge.skipped

    assert high.calls == 3
    assert agent.calls == 2

    assert result["total_low_steps"] == 2
    assert result["diffusion_plans"] == 2

    skipped = [
        event for event in result["transitions"]
        if event["event"] == "correction_skipped"
    ]

    assert len(skipped) == 1

    assert not any(
        event["event"] == "pick"
        and not event["initialized"]
        for event in result["transitions"]
    )


class SlipFakeBridge(FakeBridge):

    def step_low_level(self, action):

        if self.phase[0] == self.CARRY and self.carry_calls == 0:

            self.carry_calls += 1
            self.low_steps += 1

            return (
                self.observation(),
                torch.tensor([-5.01]),
                torch.tensor([False]),
                {
                    "phase": self.phase.clone(),
                    "pair_index": self.pair_index.clone(),
                    "slip_event": torch.tensor([True]),
                    "released": torch.tensor([False]),
                    "fold_success": torch.tensor([False]),
                    "invalid": torch.tensor([False]),
                    "timeout": torch.tensor([False]),
                    "status": {
                        "dropped": torch.tensor([False]),
                        "slipped": torch.tensor([True]),
                        "lift_verified": torch.tensor([True]),
                    },
                },
            )

        return super().step_low_level(action)


def test_slip_does_not_terminate_diffusion():

    bridge = SlipFakeBridge()
    high = FakeHighPolicy()
    agent = FakeDiffusionAgent()

    result = run_diffusion_episode(
        bridge, high, agent,
        max_iterations=20,
    )

    assert result["completed"]
    assert result["success"]
    assert not result["invalid"]

    assert high.calls == 2
    assert agent.calls == 3

    assert result["total_low_steps"] == 3
    assert result["diffusion_plans"] == 2

    slips = [
        event for event in result["transitions"]
        if event["event"] == "slip"
    ]

    assert len(slips) == 1
    assert slips[0]["slipped"]
    assert not slips[0]["invalid"]
    assert slips[0]["reward"] == pytest.approx(-5.01)
