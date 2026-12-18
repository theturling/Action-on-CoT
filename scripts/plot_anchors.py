"""Scientific figure from the archived 100 ms traces. No robot or model required."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager


def plot(root, out, font):
    fontManager.addfont(font)
    family = matplotlib.font_manager.FontProperties(fname=font).get_name()
    ink, muted, grid = "#152D43", "#52697F", "#DCE4EB"
    colors = ["#66758B", "#BF6325", "#007C73"]
    plt.rcParams.update(
        {
            "font.family": family,
            "font.weight": 300,
            "axes.titleweight": 300,
            "axes.unicode_minus": False,
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.titlecolor": ink,
            "axes.titlepad": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "grid.color": grid,
            "axes.axisbelow": True,
        }
    )

    def read(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    episodes = [r for r in read("episodes.csv") if r["condition"] == "main"]
    seconds = read("seconds.csv")
    record = json.loads((root / "summary.json").read_text())
    lengths = list(record["matched_seconds"].values())
    summary = record["main"]
    kinds = ("pca_ref", "ae_ref")
    methods = ("current", "previous", "absolute")
    short = ["当前增量", "前段修正", "绝对关节"]
    names = ["PCA", "时序 AE"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(
        left=0.128, right=0.962, top=0.817, bottom=0.141, hspace=0.50, wspace=0.29
    )
    fig.text(
        0.047,
        0.938,
        "G1 长段跟踪  /  绝对关节目标减缓了关节误差累积，水平位置仍会漂移",
        fontsize=21,
    )
    fig.text(
        0.048,
        0.893,
        "MuJoCo  ·  MorphMimic  ·  10 帧参考  ·  仿真本体反馈  ·  100 ms 延迟        每组 3 条轨迹 × 3 个预测器种子",
        fontsize=12,
        color=muted,
    )
    for col, (metric, title) in enumerate(
        [("joint_rad", "A    关节 RMSE（rad）"), ("xy_m", "B    躯干水平距离（m）")]
    ):
        ax = axes[0, col]
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(6.0, -0.7)
        ax.set_xlim(-0.02 if not col else -0.08, 1.05 if not col else 3.07)
        ax.set_xticks(np.arange(0, 0.81, 0.2) if not col else np.arange(0, 3.1, 0.5))
        pos, labels = [], []
        for ki, k in enumerate(kinds):
            for mi, m in enumerate(methods):
                y = ki * 3.35 + mi
                c = colors[mi]
                rec = [r for r in episodes if r["kind"] == k and r["mode"] == m]
                assert len(rec) == 9
                first = [
                    float(r[metric])
                    for r in seconds
                    if r["kind"] == k and r["mode"] == m and int(r["second"]) == 1
                ]
                start = np.mean(first)
                stop = start + np.mean([float(r["change_" + metric]) for r in rec])
                pos.append(y)
                labels.append((names[ki] + " · " if not col else "") + short[mi])
                ax.plot([start, stop], [y, y], lw=2.6, color=c, alpha=0.72)
                ax.scatter(
                    start, y, s=53, facecolors="white", edgecolors=c, lw=1.8, zorder=3
                )
                ax.scatter(stop, y, s=63, color=c, zorder=4)
                ax.text(
                    stop + (0.026 if not col else 0.08),
                    y,
                    f"{stop:.2f}",
                    va="center",
                    fontsize=11,
                    color=c,
                )
                if not col:
                    n = summary[k + "_" + m]["complete"]
                    ax.text(1.046, y, f"{n} / 9", ha="right", va="center", color=ink)
        ax.set_yticks(pos, labels, color=ink)
        ax.axhline(2.675, color=grid, lw=1.0)
        ax.tick_params(length=0, pad=7)
        if not col:
            ax.text(
                1.0,
                1.067,
                "全程跑满",
                ha="right",
                transform=ax.transAxes,
                fontsize=10,
                color=muted,
            )
        else:
            ax.text(
                1.0,
                1.067,
                "空心为首秒，实心为共同区间末秒",
                ha="right",
                transform=ax.transAxes,
                fontsize=10,
                color=muted,
            )
    for col, (metric, title) in enumerate(
        [
            ("joint_rad", "C    绝对关节  /  关节 RMSE（rad）"),
            ("xy_m", "D    绝对关节  /  躯干水平距离（m）"),
        ]
    ):
        ax = axes[1, col]
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 41)
        ax.set_ylim(bottom=0, top=0.45 if not col else 3.3)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.tick_params(length=0, pad=7)
        ax.set_xlabel("仿真时间（秒）")
        for ki, k in enumerate(kinds):
            samples = []
            for i in range(1, 41):
                rec = [
                    float(r[metric])
                    for r in seconds
                    if r["kind"] == k
                    and r["mode"] == "absolute"
                    and int(r["second"]) == i
                ]
                assert len(rec) == 9
                samples.append(np.mean(rec))
            c = ["#007C73", "#7850A5"][ki]
            ax.plot(
                range(1, 41),
                samples,
                label=names[ki],
                color=c,
                lw=2.3,
                ls=["-", "--"][ki],
            )
        ax.legend(loc="lower right" if not col else "upper left", ncol=2, frameon=False)
    fig.text(
        0.048,
        0.062,
        f"A、B   每个配对截到六组中最早终止的时刻，再对 9 个配对等权平均。共同区间长 {min(lengths):.2f} 至 {max(lengths):.2f} 秒，均值 {np.mean(lengths):.2f} 秒。",
        color=muted,
        fontsize=10.5,
    )
    fig.text(
        0.048,
        0.030,
        "C、D   仅比较绝对关节组的固定 40 秒区间。两种编码器每秒均有 9 次回放，曲线按秒求均值。跑满指未触发跟踪终止条件。",
        color=muted,
        fontsize=10.5,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/anchor"))
    p.add_argument("--out", type=Path, default=Path("docs/figures/anchors.png"))
    p.add_argument("--font", default="/System/Library/Fonts/Hiragino Sans GB.ttc")
    args = p.parse_args()
    plot(args.root, args.out, args.font)
