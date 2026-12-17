"""Compose synchronized Isaac Sim camera recordings and frame telemetry.

    python tools/franka_video.py runs/demo reference/franka/demo.mp4

Requires Pillow and ffmpeg with libx264. The PNG next to the video uses a
recorded push frame. Each source frame is shown once, with no interpolated
robot motion, color grading, inpainting or overlays on the cameras.
"""
import argparse
import csv
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


W, H = 1728, 972
PAPER, INK, GREEN, ORANGE = "#f8f7f1", "#192e2c", "#006b60", "#cc4914"
MUTED, HAIR, PALE = "#546764", "#cbd5cd", "#e7ebe5"
PHASES = ("locate", "approach", "probe", "identify", "reposition", "push", "score")
FIELDS = ("x_m", "y_m", "target_m", "estimate_kg", "estimate_mu", "contact_N")


@lru_cache(maxsize=None)
def font(size, style):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    name, fallback = {
        "body": ("segoeui.ttf", "DejaVuSans.ttf"),
        "bold": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("consolab.ttf", "DejaVuSansMono-Bold.ttf"),
    }[style]
    return ImageFont.truetype(str(fonts / name) if (fonts / name).is_file() else fallback, size)


def read_frames(source, hz):
    with (source / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"frame", "phase", *FIELDS}.issubset(rows[0]):
        raise ValueError("Missing frame metadata or required columns")
    for i, row in enumerate(rows):
        row["frame"] = int(row["frame"])
        row["time"] = float(row.get("time_s") or i/hz)
        if not math.isfinite(row["time"]) or row["frame"] < 0 or row["phase"] not in PHASES:
            raise ValueError(f"Invalid frame metadata at line {i+2}")
        if i and (row["frame"] != rows[i-1]["frame"]+1 or row["time"] < rows[i-1]["time"]):
            raise ValueError("Expected consecutive frame numbers and nondecreasing times")
        for key in FIELDS:
            value = float(row[key].strip() or "nan")
            row[key] = value if math.isfinite(value) else None
        for camera in ("frames", "overhead"):
            path = source / camera / f"{row['frame']:05d}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
            row[camera] = path
    return rows


def draw_frame(rows, index, fps, hz):
    row = rows[index]
    im = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(im)

    def label(x, y, value, size=21, style="bold", color=INK, anchor="lm"):
        draw.text((x, y), value, font=font(size, style), fill=color, anchor=anchor)

    def line(x1, y1, x2, y2, color=HAIR, width=2):
        draw.line((x1, y1, x2, y2), color, width)

    # Brand mark, identifiers and playback timing.
    for dy, width in [(0, 21), (13, 28), (26, 15)]:
        line(40, 41+dy, 40+width, 41+dy, ORANGE, 4)
    for x, y, color in [(66, 32, GREEN), (77, 45, INK), (62, 58, GREEN)]:
        draw.rounded_rectangle((x, y, x+20, y+16), 4, color)
    label(119, 53, "Probe to Push", 43)
    label(449, 57, "Franka Panda   /   Contact-based identification", 25, "body", MUTED)
    label(1421, 56, f"ISAAC SIM   /   {fps/hz:.2f}×", 22, "mono", GREEN, "rm")
    line(1454, 35, 1454, 76)
    label(1688, 55, f"{row['time']:.2f} s", 34, "mono", INK, "rm")
    line(40, 98, 1688, 98, INK)
    for name, x, width, caption, number in [
        ("frames", 40, 960, "Side view", "01"),
        ("overhead", 1048, 640, "Overhead RGB-D", "02"),
    ]:
        label(x, 128, number, 20, "mono", GREEN)
        label(x+41, 126, caption, 23)
        with Image.open(row[name]) as frame:
            if frame.size != (width, width*9//16):
                raise ValueError(f"Unexpected camera resolution for {row[name]}: {frame.size}")
            label(x+width, 129, f"{frame.width} × {frame.height}", 19, "mono", MUTED, "rm")
            im.paste(frame, (x, 156))

    # Measurements stay blank when the camera or estimator is unavailable.
    for x, name, key, multiplier, fmt in [
        (1048, "BLOCK X", "x_m", 1000, ".1f"),
        (1216, "TARGET X", "target_m", 1000, ".1f"),
        (1384, "MASS EST.", "estimate_kg", 1000, ".1f"),
        (1552, "FRICTION", "estimate_mu", 1, ".3f"),
    ]:
        value = row[key]
        unit = "g" if key == "estimate_kg" else "μ" if key == "estimate_mu" else "mm"
        label(x, 548, f"{name} / {unit}", 18, "mono", MUTED)
        label(x, 590, "—" if value is None else format(value*multiplier, fmt), 34,
              "bold", GREEN if x >= 1384 else INK)
    line(1048, 625, 1688, 625)
    label(1048, 666, "Visual offset from target", 24, "body", MUTED)
    offset = "—"
    if row["x_m"] is not None and row["target_m"] is not None:
        offset = f"{(row['x_m']-row['target_m'])*1000:+.1f} mm"
    label(1688, 666, offset, 31, "mono", INK, "rm")

    stage = PHASES.index(row["phase"])
    for i, name in enumerate(PHASES):
        x = 40+238*i
        color = ORANGE if i == stage else GREEN if i < stage else MUTED
        line(x, 735, x+219, 735, color if i <= stage else HAIR, 7 if i == stage else 4)
        label(x, 771, f"{i+1:02d}", 19, "mono", color)
        label(x+38, 769, name.capitalize(), 24, "bold" if i == stage else "body", color)

    # A fixed scale and playback cursor preserve comparable contact amplitudes.
    forces = [sample["contact_N"] for sample in rows]
    known = [v for v in forces if v is not None] + [0.]
    lo, hi = min(known), max(known)
    if lo == hi:
        hi = 1.
    bottom, top = 917, 822
    def X(i):
        return round(358 + 1294 * i / max(1, len(rows)-1))
    def Y(v):
        return round(bottom - (bottom-top) * (v-lo)/(hi-lo))
    label(40, 839, "Contact force", 24)
    force = "—" if forces[index] is None else f"{forces[index]:.1f} N"
    label(40, 894, force, 38, "mono", ORANGE)
    for v in (lo, hi):
        line(X(0), Y(v), X(len(rows)-1), Y(v))
        label(340, Y(v), f"{v:.1f}", 18, "mono", MUTED, "rm")
    for i in sorted({round(j*(len(rows)-1)/4) for j in range(5)}):
        label(X(i), 944, f"{rows[i]['time']:.2f} s", 17, "mono", MUTED, "mm")
        line(X(i), top, X(i), bottom, PALE, 2)
    line(X(index), top-5, X(index), bottom+6, ORANGE, 2)
    for i in range(1, index+1):
        if None not in (forces[i-1], forces[i]):
            line(X(i-1), Y(forces[i-1]), X(i), Y(forces[i]), GREEN, 4)
    if forces[index] is not None:
        x, y = X(index), Y(forces[index])
        draw.ellipse((x-7, y-7, x+7, y+7), fill=ORANGE, outline=PAPER, width=2)
    return im


def render(source, output, fps, hz, hero):
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("ffmpeg with the libx264 encoder must be on PATH")
    if not (output.suffix.lower() == ".mp4" and 0 < fps <= 120 and 0 < hz <= 240):
        raise ValueError("Expected MP4, positive playback fps and source Hz")
    rows = read_frames(source, hz)
    if hero is None:
        hero = max(rows, key=lambda r: (r["phase"] == "push", r["estimate_mu"] is not None,
                                       r["x_m"] is not None, abs(r["contact_N"] or 0)))["frame"]
    if hero not in {r["frame"] for r in rows}:
        raise ValueError("Requested hero frame is missing")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        movie, cover = Path(tmp)/"movie.mp4", Path(tmp)/"hero.png"
        command = [encoder, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "fast", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            with process.stdin as stream:
                for i, row in enumerate(rows):
                    image = draw_frame(rows, i, fps, hz)
                    if row["frame"] == hero:
                        image.save(cover)
                    stream.write(image.tobytes())
            if process.wait():
                raise RuntimeError("ffmpeg failed to encode the demo")
        movie.replace(output)
        cover.replace(output.with_suffix(".png"))
    print(f"{len(rows)} frames, {len(rows)/fps:.2f} s, {output.stat().st_size/1e6:.2f} MB. Hero frame {hero}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=12., help="Playback rate")
    parser.add_argument("--hz", type=float, default=30., help="Recorded camera rate")
    parser.add_argument("--hero-frame", type=int)
    args = parser.parse_args()
    render(args.source, args.output, args.fps, args.hz, args.hero_frame)
