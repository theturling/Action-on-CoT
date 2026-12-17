"""G1 action representations. All future poses here are labels, never policy inputs."""

from pathlib import Path

import numpy as np

# 50 Hz ticks, one-based. 20 commands, 9 preview-only ticks.
KEY = np.rint(np.linspace(1, 29, 10)).astype(int) - 1
EXEC, H, BODY, Z = 20, 29, 35, 32


def rotate(x, yaw):
    """Rotate a batch of planar deltas [..., time, channels]."""
    a = x.copy()
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    a[..., 0] = x[..., 0] * c - x[..., 1] * s
    a[..., 1] = x[..., 0] * s + x[..., 1] * c
    return a


def absolute(x, anchor):
    return rotate(x[..., :BODY], anchor[..., 5]) + anchor[..., None, :]


def future(a):
    """Join t+220..580 ms from the next 5 Hz window, verifying the common portion."""
    take = np.flatnonzero(a["ep"][1:] == a["ep"][:-1])
    j = take + 1
    if not (
        np.all(a["frame"][j] - a["frame"][take] == 6)
        and np.all(a["split"][j] == a["split"][take])
    ):
        raise ValueError("gap or split crosses an episode")
    t = a["target"][..., :BODY]
    p = a["anchor"]
    head = t[take]
    tail = absolute(t[j], p[j]) - p[take, None]
    tail = rotate(tail, -p[take, 5])
    if not np.allclose(head[:, 10:], tail[:, :10], atol=1e-5, rtol=0):
        raise ValueError("future overlap disagrees")
    return take, np.concatenate((head, tail[:, 10:19]), axis=1)


def interpolate(key, ticks=KEY):
    """Linear time interpolation of already unwrapped local xyz, RPY and joint deltas."""
    if (
        key.shape[-2:] != (len(ticks), BODY)
        or ticks[0] != 0
        or ticks[-1] != H - 1
        or np.any(np.diff(ticks) <= 0)
    ):
        raise ValueError("expect ordered knots spanning all 29 ticks")
    t = np.arange(H)
    i = np.clip(np.searchsorted(ticks, t), 1, len(ticks) - 1)
    f = ((t - ticks[i - 1]) / (ticks[i] - ticks[i - 1])).astype(key.dtype)[:, None]
    return key[..., i - 1, :] * (1 - f) + key[..., i, :] * f


def hold(x):
    if x.shape[-2] != EXEC:
        raise ValueError("only the 20-step reference may be held")
    return x[..., np.minimum(np.arange(H), EXEC - 1), :BODY]


def pose_file(data, out):
    path = Path(out)
    path.mkdir(exist_ok=True, parents=True)
    with np.load(Path(data) / "windows.npz") as a:
        np.savez_compressed(
            path / "poses.npz",
            **{k: a[k] for k in ("anchor", "target", "ep", "frame", "split")},
        )


# A tick consumes 1 command, not the 9 additional preview frames.
def clock(t, delay):
    if t < 0 or not 0 <= delay <= 10:
        raise ValueError("invalid time or latency")
    k = max(0, (t - delay) // 10)
    age = t - 10 * k
    if age >= EXEC:
        raise ValueError("expired action")
    return k, age


def active_plan(t, delay, skipped):
    """Fallback to a previously issued, still-valid chunk when the gate is silent."""
    k, j = clock(t, delay)
    if k not in skipped:
        return k, j
    if k == 0 or k - 1 in skipped or j + 10 >= EXEC:
        return None
    return k - 1, j + 10


def segments(n, blocks):
    if blocks == 0:
        return [(0, n)]
    if n < blocks:
        raise ValueError("episode shorter than test slice")
    # Deterministic disjoint slices, sampled across the episode.
    return [
        (i, i + blocks)
        for i in np.linspace(0, n - blocks, min(n // blocks, 3), dtype=int)
    ]


def before(history, ago):
    """Interpolate *past* samples of the 50 Hz simulated plant at the WBT cadence."""
    age = ago * 50
    i = int(age // 30)
    f = (age % 30) / 30
    a = history[max(0, len(history) - 1 - i)]
    b = history[max(0, len(history) - 2 - i)]
    return a * (1 - f) + b * f
