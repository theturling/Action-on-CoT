"""Render recorded MuJoCo qpos side by side. No policy inference or trajectory interpolation."""

import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = Path("runs/cause")
W, H = 1592, 914
ink = "#eff7ff"
muted = "#aac1d2"
bg = "#091726"
panel = "#13273a"
grid = "#294058"
colors = ["#f5c077", "#b4aafa", "#68d4ff", "#6de5bf"]


@lru_cache(None)
def face(n, bold):
    return ImageFont.truetype(
        "/System/Library/Fonts/Hiragino Sans GB.ttc", n, index=int(not bold)
    )


def put(d, x, y, text, size=19, color=ink, bold=False, anchor="lm"):
    d.text((x, y), text, font=face(size, bold), fill=color, anchor=anchor)


def render(e, comparison):
    tag = "走向水槽" if e == 9 else "走向柜子取盒子"
    if comparison == "steps":
        groups = [(900, "base"), (5000, "base"), (5000, "go"), (5000, "stop")]
        labels = [
            "第 900 步",
            "第 5,000 步",
            "第 5,000 步 · 前进",
            "第 5,000 步 · 站住",
        ]
        notes = [
            "原任务指令",
            "原任务指令",
            "Please walk forward now.",
            "Please stand still now.",
        ]
        title = "G1   /   Qwen4   /   MorphMimic   /   MuJoCo"
        guide = "白色虚线为原示范轨迹    ·    右两列只改变输入指令"
    elif comparison == "sensory":
        groups = [
            (5000, op) for op in ("base", "freeze", "idle_frame", "fixed_initial")
        ]
        labels = ["原模型", "冻结首帧", "静止段画面", "固定本体输入"]
        notes = [
            "录像与仿真本体",
            "首帧与仿真本体",
            "同轨迹静止帧与仿真本体",
            "录像与初始身体姿态，速度为零",
        ]
        title = "G1   /   Qwen4  第 5,000 步   /   MorphMimic   /   MuJoCo"
        guide = "白色虚线为原示范轨迹    ·    四组均保留仿真关节锚点"
    elif comparison == "early":
        groups = [
            (900, op)
            for op in ("paired", "teacher_anchor", "teacher_prior", "teacher_both")
        ]
        labels = ["原模型", "仅替换残差锚点", "仅替换本体历史", "同时替换两者"]
        notes = [
            "仿真历史与仿真锚点",
            "仿真历史与示范锚点",
            "示范历史与仿真锚点",
            "示范历史与示范锚点",
        ]
        title = "G1   /   Qwen4  第 900 步   /   MorphMimic   /   MuJoCo"
        guide = "白色虚线为示范轨迹    ·    后三组包含示范信息，仅用于诊断"
    else:
        groups = [
            (5000, op) for op in ("base", "teacher_anchor", "teacher_prior", "recover")
        ]
        labels = ["原模型", "仅替换残差锚点", "仅替换本体历史", "滞后恢复训练"]
        notes = [
            "仿真反馈",
            "使用示范关节基准",
            "使用示范本体输入",
            "仿真反馈 · 种子 42",
        ]
        title = "G1   /   Qwen4  第 5,000 步   /   MorphMimic   /   MuJoCo"
        guide = "白色虚线为示范轨迹    ·    中间两组仅用于诊断"
    runs = [
        dict(np.load(D / f"live-{step}-5" / f"{e}-initial-{op}.npz"))
        for step, op in groups
    ]
    for s in runs:
        assert len(s["pos"]) == len(s["trace"])
        np.testing.assert_allclose(s["demo"], runs[0]["demo"], atol=1e-7)
        np.testing.assert_allclose(
            s["trace"][:, 0],
            np.sqrt(
                np.mean((s["pos"][:, 7:] - s["demo"][: len(s["pos"]), 6:]) ** 2, axis=1)
            ),
            atol=1e-5,
        )
    initial = runs[0]["initial"][:2]
    ref = runs[0]["demo"][:, :2]
    goal = ref[-1] - initial
    u = goal / np.linalg.norm(goal)
    with np.load(D / "obs.npz") as f:
        rgb = f[f"rgb{e}"][np.searchsorted(f[f"j{e}"], np.arange(20) * 2)]
        if comparison == "sensory":
            import json

            idle = json.loads((D / "windows.json").read_text())[str(e)]["events"][
                "idle"
            ]
            j = f[f"j{e}"]
            i = np.searchsorted(j, 2 * idle)
            assert j[i] == 2 * idle
            still = f[f"rgb{e}"][i]
    m = mj.MjModel.from_xml_path("runs/recovery/assets/g1_amber.xml")
    m.vis.quality.shadowsize = 1536
    body = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.elevation = -10
    cam.azimuth = np.rad2deg(np.arctan2(u[1], u[0])) + 105
    xy = np.vstack([ref] + [s["pos"][:, :2] for s in runs])
    lo = xy.min(0)
    hi = xy.max(0)
    cam.lookat[:] = [*((lo + hi) * 0.5), 0.71]
    cam.distance = max(2.45, float(np.linalg.norm(hi - lo) + 0.65) * 1.52)
    along = [100 * ((s["pos"][:, :2] - initial) @ u) for s in runs] + [
        100 * ((ref - initial) @ u)
    ]
    y0 = min(-20, 20 * np.floor(min(map(min, along)) / 20))
    y1 = max(100, 20 * np.ceil(max(map(max, along)) / 20))
    assert len(ref) == 200
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "25",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(D / f"{comparison}-{e}.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    with mj.Renderer(m, 404, 380) as renderer:
        for t in range(200):
            im = Image.new("RGB", (W, H), bg)
            d = ImageDraw.Draw(im)
            put(d, 20, 37, tag, 29, ink, True)
            put(
                d,
                305,
                37,
                f"{title}      ·      EP {e}",
                21,
                muted,
            )
            put(
                d,
                W - 20,
                37,
                f"0.5×       {(t + 1) / 50:.2f} / 4.00 s",
                22,
                ink,
                True,
                "rm",
            )
            for i, s in enumerate(runs):
                x = 18 + i * 392
                c = colors[i]
                k = min(t, len(s["pos"]) - 1)
                q = s["pos"][k]
                body.qpos[:] = q
                mj.mj_forward(m, body)
                renderer.update_scene(body, camera=cam)
                d.rectangle((x, 72, x + 379, 648), fill=panel)
                d.rectangle((x, 72, x + 379, 75), fill=c)
                put(d, x + 14, 101, labels[i], 23, c, True)
                put(d, x + 14, 130, notes[i], 17, muted)
                im.paste(Image.fromarray(renderer.render()), (x, 151))
                if comparison == "sensory":
                    view = [rgb[t // 10], rgb[0], still, rgb[t // 10]][i]
                    d.rectangle((x + 5, 156, x + 106, 233), fill=c)
                    im.paste(Image.fromarray(view).resize((100, 75)), (x + 6, 157))
                put(d, x + 14, 582, "目标方向位移", 19, muted)
                put(d, x + 365, 582, f"{along[i][k]:+.1f} cm", 23, c, True, "rm")
                put(d, x + 14, 621, "瞬时关节误差", 18, muted)
                put(
                    d, x + 365, 621, f"{s['trace'][k, 0]:.3f} rad", 20, ink, False, "rm"
                )
                if t > k:
                    put(
                        d,
                        x + 14,
                        175,
                        f"仿真已停止  {(k + 1) / 50:.2f} s",
                        18,
                        ink,
                        True,
                    )
            im.paste(
                Image.fromarray(rgb[t // 10]).resize(
                    (244, 183), Image.Resampling.NEAREST
                ),
                (18, 665),
            )
            put(
                d,
                18,
                876,
                "原录像 · 各组输入见左上角"
                if comparison == "sensory"
                else "同步输入 · 录制左眼图像",
                18,
                muted,
            )
            put(d, 303, 685, "骨盆沿示范终点方向的位移  /  cm", 20, ink, True)
            put(
                d,
                W - 22,
                685,
                guide,
                18,
                muted,
                False,
                "rm",
            )

            def pt(j, v, y0=y0, y1=y1):
                return (
                    int(376 + j / 199 * 1176),
                    int(854 - (v - y0) / (y1 - y0) * 136),
                )

            for v in [y0, 0, y1]:
                g = pt(0, v)[1]
                d.line((375, g, 1553, g), fill=grid, width=2)
                put(d, 357, g, str(int(v)), 16, muted, False, "rm")
            for sec in range(5):
                px = pt(sec * 199 / 4, 0)[0]
                d.line((px, 716, px, 854), fill=grid)
                put(d, px, 882, f"{sec}s", 17, muted, False, "mm")
            for j in range(0, 199, 5):
                d.line(
                    [
                        pt(j, along[-1][j]),
                        pt(min(j + 3, 199), along[-1][min(j + 3, 199)]),
                    ],
                    fill=ink,
                    width=2,
                )
            for c, seq in zip(colors, along):
                pts = [pt(j, s) for j, s in enumerate(seq[: t + 1])]
                d.line(pts, fill=c, width=4)
                a, b = pts[-1]
                d.ellipse((a - 5, b - 5, a + 5, b + 5), fill=c)
            enc.stdin.write(im.tobytes())
            if t in (99, 199):
                im.save(D / f"{comparison}-{e}-{t}.png")
    enc.stdin.close()
    assert enc.wait() == 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    for kind in ("early", "steps", "sensory"):
        options.add_argument(f"--{kind}", action="store_const", dest="mode", const=kind)
    args = parser.parse_args()
    for episode in (9, 1000009):
        render(episode, args.mode or "compare")
