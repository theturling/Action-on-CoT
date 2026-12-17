"""Two paired diagnostics from archived data only. Requires matplotlib and a CJK font."""

import argparse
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
    plt.rcParams.update(
        {
            "font.family": family,
            "font.weight": 300,
            "axes.titleweight": 300,
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    s = json.loads((root / "summary.json").read_text())
    runs = [
        r
        for f in sorted((root / "body_full").glob("*.json"))
        for r in json.loads(f.read_text())
    ]
    order = [
        "pca_ref",
        "ae_ref",
        "knots",
        "pca",
        "ae_full",
        "native",
        "native_dense",
        "pca_mm",
        "ae_mm",
    ]
    names = [
        "10 帧参考 · PCA",
        "10 帧参考 · 时序 AE",
        "10 帧参考 · 直接输出",
        "现有 PCA",
        "20 帧含手 · 时序 AE",
        "MM 原生",
        "MM 稠密标签",
        "MM 序列 · PCA",
        "MM 序列 · 时序 AE",
    ]
    blue, green, grey, red, ink = "#3264B0", "#087C70", "#767D89", "#B64B2E", "#1D293A"
    palette = [blue, green, grey, blue, green, red, red, red, red]
    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    fig.text(
        0.026,
        0.937,
        "G1   /   ACTION-ON-COT      +      MORPHMIMIC",
        color=green,
        fontsize=10,
    )
    fig.text(
        0.026, 0.857, "单步控制误差更低，长时跟踪就更稳吗？", fontsize=21, color=ink
    )
    fig.text(
        0.027,
        0.802,
        "统一预测器训练步数   ·   3 条测试轨迹 × 3 个种子   ·   固定延迟 100 ms   ·   图像来自录制",
        fontsize=11,
        color="#56667A",
    )
    a = fig.add_axes([0.204, 0.16, 0.292, 0.54])
    b = fig.add_axes([0.594, 0.16, 0.32, 0.54])
    y = np.arange(len(order))[::-1]
    for ax in (a, b):
        ax.set_ylim(-0.55, len(order) - 0.45)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DEE6EF", lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=9, colors="#58697D", length=0, pad=6)
        for y0 in (3.5, 5.5):
            ax.axhline(y0, color="#E1E7EE", lw=0.8)
    a.set_xlim(0.04, 0.061)
    a.set_xticks([0.04, 0.045, 0.05, 0.055, 0.06])
    b.set_xlim(-0.045, 1.06)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    a.set_title(
        "A   固定控制历史的目标角 MAE（rad）",
        loc="left",
        color=ink,
        fontsize=12,
        pad=16,
    )
    b.set_title(
        "B   使用仿真本体时的运行时长占比", loc="left", color=ink, fontsize=12, pad=16
    )
    for k, label, h, color in zip(order, names, y, palette):
        d = s["predicted"][k]["paired"]["cmd_rad"]
        a.text(
            -0.055,
            h,
            label,
            transform=a.get_yaxis_transform(),
            ha="right",
            va="center",
            color=ink,
            fontsize=10.7,
        )
        a.hlines(h, 0.04, d, color=color, lw=2)
        a.scatter(d, h, s=56, color=color, zorder=4)
        a.text(d + 0.0005, h + 0.04, f"{d:.4f}", va="center", color=color, fontsize=10)
        trials = sorted(
            [r for r in runs if r["kind"] == k], key=lambda r: (r["seed"], r["ep"])
        )
        values = np.array([r["ticks"] / r["planned"] for r in trials])
        b.scatter(
            values,
            np.linspace(h - 0.245, h + 0.245, len(values)),
            s=20,
            color=color,
            alpha=0.59,
            zorder=3,
            edgecolors="none",
        )
        b.scatter(
            values.mean(),
            h,
            s=86,
            color=color,
            edgecolors="white",
            linewidth=1,
            marker="D",
            zorder=4,
        )
        b.text(
            1.025,
            h,
            f"{sum(r['completed'] for r in trials)} / {len(trials)}",
            transform=b.get_yaxis_transform(),
            va="center",
            color=ink,
            fontsize=10,
        )
    fig.text(
        0.026,
        0.069,
        "A   4,500 个控制时刻，越小越好。      B   每点对应一次长回放，菱形为平均值，右侧为跑满次数。跑满仅表示未触发终止条件。",
        color="#46576C",
        fontsize=10,
    )
    fig.savefig(out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/latent"))
    p.add_argument("--out", type=Path, default=Path("docs/figures/latent.png"))
    p.add_argument("--font", default="/System/Library/Fonts/Hiragino Sans GB.ttc")
    args = p.parse_args()
    plot(args.root, args.out, args.font)
