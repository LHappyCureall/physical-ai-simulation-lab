"""Package synchronized V10 tests from the first captured scene.

    python tools/probe_film.py runs/probes reference/scene/probes.mp4

Each original camera strip is pasted at native resolution. The 120 Hz
payload poses are sampled on the matching 30 Hz ticks. Playback is 15 fps.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .franka_video import font
else:
    from franka_video import font


SIZE = (2048, 1408)
STRIP = (960, 456)
COUNT, HZ, PLAYBACK = 91, 30, 15
POSTER = 50  # 1.65 s is halfway between samples 49 and 50. Choose the later one.
TILES = (
    ("drawer", "Drawer travel", "−Y", "Short slide stop"),
    ("door", "Door opening", "−Z rotation", "Limited hinge"),
    ("container", "Ball centre height", "Z", "Invisible insert"),
    ("tool", "Block travel", "+X", "Missing blade contact"),
)
INK, PAPER, TEAL = "#142f32", "#f8f7f1", "#006e66"
MUTED, HAIR = "#4b6563", "#ced9d4"
JADE, CORAL = "#94efd2", "#ff996d"


def readings(path):
    """Extract signed mm and degrees, in tile order, with two values per frame."""
    with np.load(path, allow_pickle=False) as archive:
        poses = archive["pose"]
        if poses.ndim != 5 or not len(poses) or poses.shape[1:] != (4, 3, 361, 7):
            raise ValueError("Expected [scene, task, variant, tick, xyz + xyzw]")
        samples = poses[0, :, 1:3, ::4].astype(float)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite values in the pose record")
    np.testing.assert_allclose(np.linalg.norm(samples[..., 3:], axis=-1), 1., atol=1e-4)
    drawer, door, ball, block = samples
    theta = -2*np.degrees(np.arctan2(door[..., 5], door[..., 6]))
    return np.stack([
        1000*(drawer[:, :1, 1] - drawer[..., 1]),
        (theta+180) % 360-180,
        1000*ball[..., 2],
        1000*(block[..., 0] - block[:, :1, 0]),
    ]).transpose(2, 0, 1)


def compose(source, frame, values):
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, colour=INK, weight="bold", anchor="lm"):
        draw.text((x, y), label, font=font(size, weight), fill=colour, anchor=anchor)

    # Progress is simulation time, independent of playback speed.
    for i, (length, colour) in enumerate(((48, TEAL), (65, INK), (32, "#d45b2a"))):
        y = 35+18*i
        draw.rounded_rectangle((44, y, 44+length, y+10), 5, fill=colour)
    text(137, 55, "Four probes for hidden faults", 56)
    text(1500, 56, "ISAAC SIM   /   0.5×", 32, TEAL, "mono", "rm")
    draw.line((1546, 34, 1546, 82), fill=HAIR, width=3)
    text(1788, 55, f"{frame/HZ:.2f} s", 44, INK, "mono", "rm")
    text(2004, 56, "/ 3.00 s", 35, MUTED, "mono", "rm")
    progress = 44 + round(1960*frame/(COUNT-1))
    draw.line((44, 114, 2004, 114), fill=HAIR, width=5)
    draw.line((44, 114, progress, 114), fill=TEAL, width=5)
    draw.ellipse((progress-9, 105, progress+9, 123), fill=TEAL)

    for i, (kind, title, axis, fault) in enumerate(TILES):
        x, y = 44 + (i % 2)*1000, 199 + (i//2)*622
        path = source / "frames" / kind / f"{frame:04d}.jpg"
        with Image.open(path) as strip:
            if strip.size != STRIP or strip.mode != "RGB":
                raise ValueError(f"Expected a 960 × 456 RGB frame in {path}")
            image.paste(strip, (x, y))
        text(x, y-43, f"0{i+1}", 29, TEAL, "mono")
        text(x+60, y-44, title, 37)
        title_w = draw.textlength(title, font=font(37, "bold"))
        text(x+82+title_w, y-42, "·  "+axis, 29, TEAL)
        text(x+960, y-42, fault, 29, MUTED, "body", "rm")

        # The halves in each camera strip are always reconstructed, then faulty.
        line = y+STRIP[1]
        draw.rectangle((x, line, x+959, line+79), fill=INK)
        draw.line((x+480, line+16, x+480, line+63), fill="#50726e", width=2)
        for j, (label, accent) in enumerate((("Reconstructed", JADE), ("Fault", CORAL))):
            left, mid = x+480*j, line+39
            draw.rounded_rectangle((left+20, mid-15, left+27, mid+15), 3, fill=accent)
            text(left+44, mid, label, 28, PAPER)
            value = float(values[i, j])
            unit = "°" if kind == "door" else " mm"
            number = f"{0. if abs(value) < .05 else value:.1f}"
            text(left+458, mid, number+unit, 36, accent, "mono", "rm")
    return image


def render(source, output):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an MP4 output file")
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("Install FFmpeg with libx264")
    values = readings(source/"traces.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        film, still = Path(folder)/"film.mp4", Path(folder)/"poster.jpg"
        cmd = [encoder, "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(PLAYBACK), "-i", "pipe:0", "-an",
               "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
               "-color_range", "tv", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "fast",
               "-threads", "4", "-crf", "16", "-g", str(PLAYBACK), "-movflags", "+faststart", str(film)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin as stream:
                for i in range(COUNT):
                    image = compose(source, i, values[i])
                    if i == POSTER:
                        image.save(still, quality=96, subsampling=0)
                    stream.write(image.tobytes())
            if process.wait():
                raise RuntimeError("FFmpeg could not encode the synchronized panel")
        film.replace(output)
        still.replace(output.with_suffix(".jpg"))
    print(f"{output} ({COUNT} frames at {PLAYBACK} fps, poster at {POSTER/HZ:.3f} s simulation time)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
