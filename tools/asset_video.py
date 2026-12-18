"""Encode one completed 30 Hz Isaac Sim asset capture without retiming it.

python tools/asset_video.py runs/canopy2 reference/assets/canopy --frame 54
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image


FPS = 30
COUNT = 121
SIZE = (1280, 720)


def package(source, output, frame):
    if (source / "complete.txt").read_text(encoding="utf8").strip() != "OK":
        raise ValueError("The simulation did not finish")
    trace = json.loads((source / "trace.json").read_text(encoding="utf8"))
    if (trace["fps"] != FPS or tuple(trace["resolution"]) != SIZE or
            len(trace["time"]) != COUNT or not trace["metrics"] or
            any(not math.isclose(t, i/FPS, abs_tol=1e-6) for i, t in enumerate(trace["time"]))):
        raise ValueError("Expected a verified 1280 × 720 run with 121 samples at 30 Hz")
    if not 0 <= frame < COUNT:
        raise ValueError("Choose a still frame from 0 to 120")
    images = sorted((source / "frames").glob("*.jpg"))
    if [p.name for p in images] != [f"{i:04d}.jpg" for i in range(COUNT)]:
        raise ValueError("Expected consecutive JPEG frames 0000 through 0120")
    for path in images:
        with Image.open(path) as image:
            if image.size != SIZE or image.mode != "RGB":
                raise ValueError(f"Unexpected frame format in {path}")
    encoder = shutil.which("ffmpeg")
    if not encoder:
        raise RuntimeError("Install FFmpeg with libx264")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        temp = Path(folder)
        for name in ("trace.json", "mesh.json"):
            shutil.copyfile(source / name, temp / name)
        shutil.copyfile(images[frame], temp / "still.jpg")
        # JPEGs store full-range YCbCr. Explicitly convert the colour matrix
        # for HD video and label the limited-range stream for browser players.
        conversion = "scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709"
        subprocess.run([
            encoder, "-nostdin", "-loglevel", "error", "-xerror", "-framerate", str(FPS),
            "-start_number", "0", "-i", str(source / "frames" / "%04d.jpg"), "-an",
            "-vf", conversion, "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "iec61966-2-1", "-color_range", "tv", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-threads", "4", "-crf", "16", "-preset", "fast",
            "-g", str(FPS), "-movflags", "+faststart", str(temp / "demo.mp4"),
        ], check=True)
        for name in ("demo.mp4", "still.jpg", "mesh.json", "trace.json"):
            (temp / name).replace(output / name)
    print(f"{output} · {COUNT} frames at {FPS} Hz · still {frame:04d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", required=True, type=int)
    args = parser.parse_args()
    package(args.source, args.output, args.frame)
