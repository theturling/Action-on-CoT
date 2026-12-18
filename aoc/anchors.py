"""Pose anchors for decoded 10-knot G1 references. No demonstration input at runtime."""

import numpy as np

from .latent import BODY, H, absolute

MODES = ("current", "absolute", "previous", "previous_q", "absolute_yaw")
GAINS = (0.25, 0.5, 0.75)


def absolute_joints(ref, anchor):
    """Re-label only joints. Leave xyz and RPY deltas in the original frame."""
    out = ref.copy()
    out[..., 6:] += anchor[:, None, 6:]
    return out


def corrected(live, previous, alpha, joints_only=False):
    """Fuse last commanded reference at *now* and actual state. Alpha weights live."""
    if not 0 <= alpha <= 1:
        raise ValueError("feedback gain outside [0,1]")
    if previous is None or alpha == 1:
        return live.copy()
    gap = live - previous
    gap[3:6] = np.arctan2(np.sin(gap[3:6]), np.cos(gap[3:6]))
    anchor = previous + alpha * gap
    if joints_only:
        anchor[:6] = live[:6]
    return anchor


def restore(y, live, previous, mode, alpha=None):
    """Return the predicted world-frame plan and its frame zero for FK."""
    if mode not in MODES or y.shape != (H, BODY) or live.shape != (BODY,):
        raise ValueError("invalid representation or shape")
    use_previous = mode in ("previous", "previous_q", "absolute_yaw")
    if use_previous != (alpha is not None):
        raise ValueError("provide a gain only for reference feedback")
    origin = (
        corrected(live, previous, alpha, mode == "previous_q") if use_previous else live
    )
    if mode == "absolute_yaw":
        # Isolate yaw memory. Keep origin XYZ, roll, pitch and FK starting q live.
        yaw = origin[5]
        origin = live.copy()
        origin[5] = yaw
    ref = absolute(y[None], origin[None])[0]
    if mode in ("absolute", "absolute_yaw"):
        ref[:, 6:] = y[:, 6:]
    return ref, origin
