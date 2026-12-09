"""Batched (N parallel environments) reward and termination terms for cloth folding.

Same rules as scripts/learning/reward.py, which works on one cloth with corners (4, 3).
Here corners are (N, 4, 3) and every function returns one value per environment.
"""
from __future__ import annotations

import torch

# Same weights as scripts/learning/reward.py so the two agree for one environment
DISTANCE_WEIGHT = 10.0
SUCCESS_BONUS = 10.0
DROP_PENALTY = -5.0
# -0.01 made a successful fold (~1700 low steps -> -17) score below a failed
# first pick (-1), so PPO could learn to fail early. With -0.002 a success is
# about +9 and still positive with two corrections (~5000 steps).
STEP_PENALTY = -0.002
# Added to the high-level option when the scripted pick fails (no low-level
# action follows). Same size as a drop, so quitting by a bad pick never beats
# continuing the fold.
PICK_FAIL_PENALTY = -5.0


def pair_distances(corners, pairs):
    """Distance of each target corner pair. corners (N, 4, 3), pairs [(i, j), ...] -> (N, P)."""
    # 1. pairs 에서 앞뒤 모서리 인덱스 각각 분리
    first = [i for i,j in pairs]
    second = [j for i,j in pairs]

    # 2. 모든 N개 환경에서 해당 모서리 좌표들을 추출 -> shape: (N, P, 3)
    c1 = corners[:, first, :]
    c2 = corners[:, second, :]

    # 3. 두 모서리 간의 차이 벡터 계산 -> shape: (N, P, 3)
    diff = c1 - c2

    # 4. 거리 계산 -> shape: (N, P)
    distances = torch.linalg.vector_norm(diff, dim=-1)

    return distances


def keypoint_distance(corners, pairs):
    """Mean pair distance per environment -> (N,)."""
    return pair_distances(corners, pairs).mean(dim=-1)


def fold_success(corners, pairs, threshold=0.02):
    """True where every pair is within threshold [m] -> (N,) bool."""
    distances = pair_distances(corners, pairs)
    return (distances <= threshold).all(dim=-1)


def cloth_dropped(carried_z, hand_z, grasping, table_z=0.0, drop_height=0.01, drop_hand_height=0.06):
    """True where the carried corner fell onto the table while the hand is still up -> (N,) bool.

    Same rule as scripts/grasp/rectangular_fold_demo.py (--drop_height, --drop_hand_height):
    the held corner is less than drop_height above the table while the TCP is more than
    drop_hand_height above it. When the hand comes down with the corner at the end of the
    fold, both are low, so that is not counted as a drop.

    carried_z: (N,) world z of the held corner [m] (physical picker: the corner's real position)
    hand_z:    (N,) world z of the TCP [m]
    grasping:  (N,) bool, only environments that are holding a corner can drop it
    table_z:   table top height [m]; 0 in the Isaac Lab cloth task (table_top_z in the demo)
    """
    corner_on_table = (carried_z - table_z) < drop_height
    hand_up = (hand_z - table_z) > drop_hand_height
    return grasping & corner_on_table & hand_up


def update_lift_reference(
    carried_z, hand_z, start_z, active,
    lift_verified, hand_ref_z, min_rise=0.015,
):
    # Record the TCP height once when the cloth first follows the lift.
    newly_verified = (
        active
        & ~lift_verified
        & ((carried_z - start_z) >= min_rise)
    )
    hand_ref_z = torch.where(
        newly_verified, hand_z, hand_ref_z
    )
    return lift_verified | newly_verified, hand_ref_z


REWARD_TERMS = ("dist", "success", "drop", "slip", "step")


def fold_reward_terms(previous_corners, current_corners, pairs, success, dropped, slipped=None,
                      success_bonus=SUCCESS_BONUS):
    """Each reward term separately -> dict of (N,) tensors, keys REWARD_TERMS.

    fold_reward() is the sum of these terms. `dropped` and `slipped` use the
    same penalty; pass slipped only for steps that are NOT already dropped so
    the sum matches fold_reward(..., dropped | slipped).
    """
    # 1. 이전 평균 거리와 현재 평균 거리 계산
    prev_dist = keypoint_distance(previous_corners, pairs)
    curr_dist = keypoint_distance(current_corners, pairs)
    if slipped is None:
        slipped = torch.zeros_like(dropped)
    return {
        # 2. 거리 변화량에 따른 보상 -> (N, )
        "dist": DISTANCE_WEIGHT * (prev_dist - curr_dist),
        # 3. 성공 보너스 및 떨어짐·미끄러짐 패널티 -> (N,)
        "success": success_bonus * success.float(),
        "drop": DROP_PENALTY * dropped.float(),
        "slip": DROP_PENALTY * slipped.float(),
        # 4. 스텝 페널티 -> (N,)
        "step": torch.full_like(prev_dist, STEP_PENALTY),
    }


def fold_reward(previous_corners, current_corners, pairs, success, dropped,
                success_bonus=SUCCESS_BONUS):
    """Reward per environment -> (N,). success, dropped: (N,) bool."""
    terms = fold_reward_terms(previous_corners, current_corners, pairs, success, dropped,
                              success_bonus=success_bonus)
    # 모든 항 합치기 (기존과 같은 순서) -> (N,)
    return terms["dist"] + terms["success"] + terms["drop"] + STEP_PENALTY


def update_correction_streak(
    corners, pairs, threshold, active, streak,
    required_checks=4,
):
    """Check whether an ungrasped correction can be cancelled."""
    folded = fold_success(corners, pairs, threshold)

    streak = torch.where(
        active & folded,
        streak + 1,
        torch.zeros_like(streak),
    )

    cancelled = active & (streak >= required_checks)

    return streak, cancelled
