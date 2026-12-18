"""Render recorded simulator poses and measured joint errors for one paired test."""

import argparse
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for family in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--xml", type=Path, default=Path("runs/recovery/assets/g1_amber.xml")
    )
    p.add_argument("--root", type=Path, default=Path("runs/recovery/test"))
    p.add_argument("--out", type=Path, default=Path("runs/recovery/paired.mp4"))
    args = p.parse_args()
    seq = [
        dict(np.load(args.root / (v + "_pca_ref_42") / "1000009_112_1.npz"))
        for v in ("clean", "replay")
    ]
    np.testing.assert_array_equal(seq[0]["qpos"][:55], seq[1]["qpos"][:55])
    np.testing.assert_array_equal(seq[0]["target"], seq[1]["target"])
    model = mj.MjModel.from_xml_path(str(args.xml.resolve()))
    model.vis.quality.shadowsize = 1024
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.lookat[:] = [1.23, -0.075, 0.73]
    cam.distance = 2.03
    cam.azimuth = 158
    cam.elevation = -10
    w, h = 1120, 810
    colors = ["#ffba68", "#67e6cc"]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "25",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    label = font(21)
    small = font(16)
    title = font(25)
    with (
        mj.Renderer(model, 476, 550) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for i in range(0, 160, 2):
            img = Image.new("RGB", (w, h), "#111d2b")
            d = ImageDraw.Draw(img)
            d.text(
                (23, 15), "G1   /   Matched arm perturbation", fill="white", font=title
            )
            phase = (
                "Common prefix"
                if i < 25
                else "Reference offset"
                if i < 55
                else "Policy recovery"
            )
            d.text(
                (1096, 18),
                f"{phase}     {i / 50:.2f} s",
                fill="#d8e3f0",
                font=label,
                anchor="ra",
            )
            for j, (s, c) in enumerate(zip(seq, colors, strict=True)):
                x = 7 + j * 556
                data.qpos[:] = s["qpos"][i]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                img.paste(Image.fromarray(renderer.render()), (x, 93))
                d.text(
                    (x + 15, 57),
                    ["Demonstrations only", "With simulated histories"][j],
                    fill=c,
                    font=label,
                )
                d.text(
                    (x + 535, 58),
                    f"{s['metrics'][i, 0]:.3f} rad",
                    fill=c,
                    font=label,
                    anchor="ra",
                )
            d.text(
                (22, 582),
                "29-joint RMSE to demonstration  (rad)",
                font=small,
                fill="white",
            )
            d.text(
                (1094, 582),
                "MuJoCo   /   PCA   /   seed 42   /   episode 1000009   /   offset 112",
                font=small,
                fill="#b9ccdb",
                anchor="ra",
            )

            def xx(f):
                return 66 + 1018 * f / 160

            def yy(v):
                return 767 - 300 * v

            d.rectangle((xx(25), 612, xx(55), 767), fill="#433745")
            for v in [0, 0.2, 0.4]:
                d.line((66, yy(v), 1084, yy(v)), fill="#3f5163")
                d.text((52, yy(v)), f"{v:.1f}", font=small, fill="#b9ccdb", anchor="rm")
            for a in [0, 25, 55, 100, 155]:
                d.text(
                    (xx(a), 779),
                    f"{a / 50:.1f}s",
                    font=small,
                    fill="#b9ccdb",
                    anchor="ma",
                )
            d.line((xx(55), 612, xx(55), 767), fill="#d8e3f0", width=2)
            for s, c in zip(seq, colors, strict=True):
                pts = [(xx(t), yy(v)) for t, v in enumerate(s["metrics"][: i + 1, 0])]
                if i:
                    d.line(pts, fill=c, width=3)
                x, y = pts[-1]
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=c)
            if i == 126:
                img.save(args.out.with_suffix(".png"))
            enc.stdin.write(img.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
