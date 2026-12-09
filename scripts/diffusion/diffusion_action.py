import numpy as np

DIFFUSION_ACTION_SIZE = 4
ACTION_INDICES = [0, 1, 2, 7]


def check_action_bounds(low, high):
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)

    if low.shape not in ((4,), (8,)) or high.shape != low.shape:
        raise ValueError("Invalid action bounds shape")

    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Non-finite action bounds")

    if np.any(high <= low):
        raise ValueError("Invalid action bounds")

    return low, high


def decode_action_4d(action, low, high, fixed_quat):
    action = np.asarray(action, dtype=np.float32)
    quat = np.asarray(fixed_quat, dtype=np.float32)

    low, high = check_action_bounds(low, high)

    if action.shape != (4,) or low.shape != (4,):
        raise ValueError("Expected 4-D action")

    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("Invalid fixed quaternion")

    if not np.isfinite(action).all():
        raise ValueError("Invalid action")

    magnitude = np.linalg.norm(quat)

    if magnitude < 1e-6:
        raise ValueError("Zero fixed quaternion")

    quat = quat / magnitude

    decoded = low + 0.5 * (np.clip(action, -1, 1) + 1) * (high - low)

    gripper = 1.0 if decoded[3] >= 0 else -1.0

    return np.concatenate([
        decoded[:3],
        quat,
        [gripper],
    ]).astype(np.float32)
