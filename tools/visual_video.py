"""Compose a camera and contact replay from an actual Isaac Sim Panda launch.

    python tools/visual_video.py runs/visual_launch01 reference/visual/franka/demo.mp4

The studio JPEGs and overhead RGB arrays are shown at their recorded sizes.
Each source frame appears once. The trajectory panel reads only vision and
known geometry. A missing detection interrupts the line and hides the object.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .franka_video import W, H, GREEN, HAIR, INK, MUTED, ORANGE, PAPER, font
else:
    from franka_video import W, H, GREEN, HAIR, INK, MUTED, ORANGE, PAPER, font


COLORS = ("#ffdf44", "#ff7761", "#51e298", "#ea85ff")
FELT, GRID = "#1d343c", "#304850"


def load(source):
    meta = json.loads((source / "launch.json").read_text(encoding="utf8"))
    hz, n = meta["fps"], meta["frames"]
    if hz != 30 or n < 2 or not meta["studio"]:
        raise ValueError("Expected a 30 Hz launch captured with --studio")
    with np.load(source / "raw.npz", allow_pickle=False) as raw:
        arrays = {key: raw[key] for key in ("rgb", "attrs", "vision", "contact", "paddle", "t")}
    for key, shape in [("rgb", (n, 360, 640, 3)), ("vision", (n, 4, 4)), ("attrs", (4, 6)),
                       ("paddle", (n-1,)), ("contact", (n-1, 4, 4)), ("t", (n,))]:
        if arrays[key].shape != shape:
            raise ValueError(f"Invalid shape for {key}")
    np.testing.assert_allclose(arrays["t"], np.arange(n) / hz, atol=1e-6)
    pair = arrays["contact"]
    np.testing.assert_allclose(pair, pair.swapaxes(1, 2))
    if any((a < 0).any() or not np.isfinite(a).all() for a in (pair, arrays["paddle"])):
        raise ValueError("Impulse magnitudes must be nonnegative and finite")
    # Each interval ends at the next frame. Count each reciprocal pair once.
    increments = np.column_stack((arrays["paddle"], np.triu(pair, 1).sum(axis=(1, 2))))
    arrays["totals"] = np.vstack(([0., 0.], increments.cumsum(axis=0, dtype=float)))
    arrays["side"] = [source / "frames" / f"{i:05d}.jpg" for i in range(n)]
    for path in arrays["side"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    return arrays


def tracks(history, shapes):
    """An equal-scale 560 × 300 mm map, Y upwards, centered in the arena."""
    # Supersample the geometry only. Both camera frames remain unchanged.
    scale = 3
    width, height = 640 * scale, 343 * scale
    pixels = width / .56
    im = Image.new("RGB", (width, height), FELT)
    draw = ImageDraw.Draw(im)

    def project(x, y):
        return round(width/2 + pixels*x), round(height/2 - pixels*y)

    def dot(x, y, radius, fill):
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill)

    for i in range(-5, 6):
        draw.line((project(.05*i, -.15), project(.05*i, .15)), GRID, scale)
    for i in range(-2, 3):
        draw.line((project(-.28, .05*i), project(.28, .05*i)), GRID, scale)
    for trace, color in zip(history.transpose(1, 0, 2), COLORS):
        last = None
        for i, (x, y, _, quality) in enumerate(trace):
            if quality <= 0 or not np.isfinite([x, y]).all():
                last = None
                continue
            here = project(x, y)
            if last is not None:
                draw.line((last, here), color, 3*scale)
            if i % 15 == 0:
                dot(*here, 4*scale, color)
            last = here
    for row, (box, hx, hy), color in zip(history[-1], shapes, COLORS):
        x, y, yaw, quality = row
        if quality <= 0 or not np.isfinite(row).all():
            continue
        if box:
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [project(x + c*u - s*v, y + s*u + c*v)
                       for u, v in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]
            draw.polygon(corners, fill=color, outline=FELT, width=2*scale)
        else:
            dot(*project(x, y), round(pixels*hx), FELT)
            dot(*project(x, y), round(pixels*hx)-2*scale, color)
        dot(*project(x, y), 4*scale, FELT)
    return im.resize((640, 343), Image.Resampling.LANCZOS)


def compose(data, i):
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=23, style="bold", color=INK, anchor="lm"):
        draw.text((x, y), value, font=font(size, style), fill=color, anchor=anchor)

    def line(x1, y1, x2, y2, color=HAIR, width=2):
        draw.line((x1, y1, x2, y2), color, width)

    def heading(x, y, index, name):
        text(x, y+2, index, 20, "mono", GREEN)
        text(x+40, y, name)

    for dy, length in [(0, 21), (13, 28), (26, 15)]:
        line(40, 41+dy, 40+length, 41+dy, ORANGE, 4)
    for x, y, color in [(66, 32, GREEN), (77, 45, INK), (62, 58, GREEN)]:
        draw.rounded_rectangle((x, y, x+20, y+16), 4, color)
    text(119, 53, "One push, four bodies", 43)
    text(617, 57, "Franka Panda   /   Vision-guided contact", 25, "body", MUTED)
    text(1421, 56, "ISAAC SIM   /   0.40×", 22, "mono", GREEN, "rm")
    line(1454, 35, 1454, 76)
    text(1688, 55, f"{data['t'][i]:.2f} s", 34, "mono", INK, "rm")
    line(40, 98, 1688, 98, INK)

    heading(40, 126, "01", "Robot view")
    text(1000, 128, "RTX  /  30 Hz", 19, "mono", MUTED, "rm")
    with Image.open(data["side"][i]) as side:
        if side.size != (960, 540):
            raise ValueError("Expected 960 × 540 studio frames")
        image.paste(side, (40, 156))
    heading(1048, 126, "02", "Overhead camera")
    text(1688, 128, "RGB-D  /  30 Hz", 19, "mono", MUTED, "rm")
    image.paste(Image.fromarray(data["rgb"][i]), (1048, 156))

    history = data["vision"][:i+1]
    heading(1048, 546, "03", "Visual tracks")
    visible = np.count_nonzero(history[-1, :, 3] > 0)
    text(1688, 548, f"{visible} / 4 visible", 19, "mono", MUTED, "rm")
    image.paste(tracks(history, data["attrs"][:, :3]), (1048, 575))
    text(1048, 945, "560 × 300 mm arena", 18, "mono", MUTED)
    text(1688, 945, "Dots every 0.5 s", 18, "mono", MUTED, "rm")

    heading(40, 732, "04", "Cumulative normal impulse")
    totals = data["totals"]
    for series, x, name, color in [(0, 462, "Paddle", ORANGE), (1, 716, "Body pairs", GREEN)]:
        line(x, 733, x+21, 733, color, 5)
        text(x+32, 732, name, 20, "body")
        text(x + (226 if series == 0 else 284), 733,
             f"{totals[i, series]:.3f} N·s", 21, "mono", color, "rm")

    top, bottom = 782, 915
    maximum = max(.1, math.ceil(10 * totals.max()) / 10)
    last = data["t"][-1]

    def X(seconds):
        return round(105 + 862 * seconds / last)

    def Y(impulse):
        return round(bottom - (bottom - top) * impulse / maximum)

    for v in (0., maximum/2, maximum):
        line(X(0), Y(v), X(last), Y(v))
        text(90, Y(v), f"{v:.2f}", 18, "mono", MUTED, "rm")
    for tick in np.linspace(0, last, 6):
        line(X(tick), top, X(tick), bottom, HAIR, 1)
        text(X(tick), 945, f"{tick:.2f} s", 18, "mono", MUTED, "mm")
    x = X(data["t"][i])
    line(x, top-7, x, bottom+5, INK, 2)
    for series, color in enumerate((ORANGE, GREEN)):
        prev = X(0), Y(0)
        for time, value in zip(data["t"][1:i+1], totals[1:i+1, series]):
            nxt = X(time), Y(value)
            line(*prev, nxt[0], prev[1], color, 4)
            line(nxt[0], prev[1], *nxt, color, 4)
            prev = nxt
        y = Y(totals[i, series])
        draw.ellipse((x-7, y-7, x+7, y+7), fill=color, outline=PAPER, width=2)
    return image


def render(source, output, hero):
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("Install ffmpeg with libx264")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 output path")
    data = load(source)
    n = len(data["t"])
    if hero is None:
        hero = min(n-1, int(np.argmax(data["paddle"])) + 11)
    if not 0 <= hero < n:
        raise ValueError("Requested cover frame is missing")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        movie, cover = Path(tmp)/"movie.mp4", Path(tmp)/"cover.png"
        cmd = [encoder, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", "12", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin as stream:
                for i in range(n):
                    image = compose(data, i)
                    if i == hero:
                        image.save(cover)
                    stream.write(image.tobytes())
            if process.wait():
                raise RuntimeError("ffmpeg encoding failed")
        movie.replace(output)
        cover.replace(output.with_suffix(".png"))
    print(f"{n} frames, {n/12:.2f} s, {output.stat().st_size/1e6:.2f} MB. Cover frame {hero}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hero-frame", type=int)
    args = parser.parse_args()
    render(args.source, args.output, args.hero_frame)
