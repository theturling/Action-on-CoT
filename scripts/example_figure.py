"""Read an offline replay export and compare an individual forecast to raw sensors."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    x = np.load(root / "comparison.npz")
    report = json.loads((root / "example.json").read_text())
    frames = plt.imread(root / "ego.png")
    fig = plt.figure(figsize=(12, 6.6))
    ink = "#132c40"
    dim = "#587084"
    teal = "#087776"
    orange = "#c35122"
    fig.text(
        0.055,
        0.925,
        f"Qwen4   /   Step {report['step']}     •     G1 dishwasher sequence",
        color=ink,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.055,
        0.868,
        "Four successive observations, 200 ms apart. Each action uses only the images and joint history available at that time.",
        fontsize=11,
        color=dim,
    )
    for i, im in enumerate(np.split(frames, 4, axis=1)):
        axis = fig.add_axes((0.055 + i * 0.227, 0.535, 0.21, 0.29))
        axis.imshow(im)
        axis.axis("off")
        fig.text(
            0.064 + i * 0.227,
            0.492,
            f"Frame {report['frames'][i]}     P(action) {report['gate'][i]:.2f}",
            fontsize=10,
            weight="bold",
            color=ink,
        )
    ax = fig.add_axes((0.085, 0.13, 0.40, 0.247))
    bx = fig.add_axes((0.565, 0.13, 0.39, 0.247))
    t = np.arange(13) * 1000 / 30
    target = x["actual"]
    pred = x["pred"][0, :20]
    pts = np.arange(1, 21) * 20
    # Ground truth is shown on its own clock. Compare at exact common timestamps.
    h = np.arange(1, 5) * 100
    raw = target[3::3]

    def err(v):
        return np.sqrt(np.mean((v - raw) ** 2, axis=1))

    ax.plot(h, err(pred[4::5]), "-o", color=orange, lw=2, label="Qwen4 forecast")
    ax.plot(h, err(target[0]), "--s", color=dim, lw=1.5, label="Hold current pose")
    ax.set_title(
        "A   All joints from the first decision",
        loc="left",
        fontsize=12,
        pad=12,
        weight="bold",
        color=ink,
    )
    ax.set(xticks=h, xlabel="Horizon (ms)", ylabel="RMSE (rad)", ylim=(0, 0.4))
    bx.plot(pts, pred[:, 18], color=orange, lw=2.2, label="Qwen4 forecast")
    bx.plot(t, target[:, 18], "-o", color=teal, lw=1.4, ms=3, label="G1 measurement")
    bx.set_ylim(-0.12, 1.1)
    bx.set_title(
        "B   Left elbow from the first decision",
        loc="left",
        fontsize=12,
        pad=12,
        weight="bold",
        color=ink,
    )
    bx.set(xticks=[0, *h], xlabel="Horizon (ms)", ylabel="Angle (rad)")
    for a in (ax, bx):
        a.grid(axis="y", lw=0.8, color="#dfebef")
        a.set_axisbelow(True)
        a.spines[["top", "left", "right"]].set_visible(False)
        a.spines["bottom"].set_color("#c5d6dd")
        a.tick_params(axis="both", length=0, labelsize=9, pad=5, colors=dim)
        a.legend(loc="upper left", fontsize=8.7, frameon=False, ncol=2)
    fig.text(
        0.055,
        0.025,
        "Offline output only. Neither the reference nor the predicted action was sent to a robot.",
        fontsize=9,
        color=dim,
    )
    fig.savefig(root / "validation-example.png", dpi=150)


if __name__ == "__main__":
    main()
