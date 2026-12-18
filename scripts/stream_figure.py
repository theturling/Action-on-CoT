"""Plot recorded, paired small-backbone validation data only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path("results/streams")


def means(file):
    return json.loads((root / file).read_text())["means"]


fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.7, 5.1))
fig.subplots_adjust(left=0.075, right=0.97, bottom=0.21, top=0.71, wspace=0.27)
ink = "#182f47"
teal = "#087f77"
orange = "#c36226"
gray = "#546576"
sky = "#3567b5"
fig.text(
    0.075,
    0.9,
    "G1  /  Joint prediction by training budget and horizon",
    fontsize=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.075,
    0.825,
    "Small Qwen4 configuration   •   3 seeds   •   48 fixed validation segments   •   Lower joint RMSE is better",
    fontsize=11,
    color=gray,
)
a = means("ablation.json")
steps = [0, 240, *range(400, 3201, 400)]
ax.plot(
    steps,
    [a["duplex_" + str(s)]["joint_rmse"] for s in steps],
    "-o",
    color=teal,
    linewidth=2.5,
    markersize=4,
    label="Interleaved model",
)
ax.axhline(a["duplex_0"]["hold_rmse"], ls="--", color=gray, label="Hold current joints")
ax.set(
    ylim=(0.066, 0.244),
    xticks=[0, 800, 1600, 2400, 3200],
    xlabel="Optimizer steps",
    ylabel="Joint RMSE (rad)",
)
ax.legend(frameon=False, fontsize=9)
ax.set_title(
    "A   All 10 decoded knots",
    loc="left",
    color=ink,
    fontsize=12,
    weight="bold",
    pad=10,
)
bx.set_title(
    "B   Original joint measurements at 3,200 steps",
    loc="left",
    color=ink,
    fontsize=12,
    weight="bold",
    pad=10,
)
t = [100, 200, 300, 400]
b = means("interventions.json")
c = means("early.json")
for name, key, data, color, style in [
    ("Standard", "model", b, teal, "-o"),
    ("Early weight", "model", c, orange, "--D"),
    ("Hold", "hold", b, gray, ":s"),
    ("Constant velocity", "velocity", b, sky, "-.^"),
]:
    bx.plot(
        t,
        [data[f"{key}_{i}ms"] for i in t],
        style,
        color=color,
        markersize=4,
        linewidth=1.8,
        label=name,
    )
bx.set(xticks=t, xlabel="Horizon (ms)", ylabel="Joint RMSE (rad)", ylim=(0.015, 0.153))
bx.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=False, columnspacing=0.7)
for axis in (ax, bx):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#bdc8d4")
    axis.grid(axis="y", color="#e0e7ed", lw=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", colors=gray, labelsize=9, length=0, pad=7)
    axis.xaxis.label.set_color(ink)
    axis.yaxis.label.set_color(ink)
fig.text(
    0.075,
    0.03,
    "The 200 ms refresh interval is shorter than the 400 ms execution horizon. Panel A also includes 180 ms of preview.",
    color=gray,
    fontsize=9,
)
fig.savefig("docs/figures/g1-stream-evaluation.png", dpi=150)
