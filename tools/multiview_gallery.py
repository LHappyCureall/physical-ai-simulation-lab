"""Embed the saved, packed XYZ grids and two unseen RGB frames in an offline gallery."""
import argparse
import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_lab.protocol import HEIGHT, PITCH, SHAPE, WIDTH, names, views


TEMPLATE = Path(__file__).resolve().parents[1]/"docs"/"multiview.template.html"


def _encode(data):
    return base64.b64encode(data).decode("ascii")


def _photo(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=94, subsampling=0)
    return "data:image/jpeg;base64,"+_encode(stream.getvalue())


def _capture(folder):
    with np.load(folder/"held.npz", allow_pickle=False) as data:
        rgb = data["rgb"]
        if rgb.shape != (2, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected two held-out RGB images in {folder}")
    modes = ("one", "multi", "truth")
    total = int(np.prod(SHAPE))
    grids = {}
    with np.load(folder/"volumes.npz", allow_pickle=False) as data:
        for key in modes:
            raw = data[key]
            if raw.dtype != np.uint8 or raw.size != (total+7)//8:
                raise ValueError(f"Expected packed occupancy for {folder}/{key}")
            grids[key] = np.unpackbits(raw, count=total).astype(bool)
    truth = grids["truth"]
    result = dict(name=folder.name, rgb=[_photo(im) for im in rgb])
    for key, v in grids.items():
        if not v.any():
            raise ValueError(f"Empty occupancy for {folder}/{key}")
        compressed = gzip.compress(np.packbits(v).tobytes(), compresslevel=6, mtime=0)
        result[key] = dict(grid=_encode(compressed), cells=int(v.sum()),
                           iou=float((v & truth).sum()/(v | truth).sum()))
    return result


def build(root, output):
    cameras = []
    for eye, target, _ in views()[-2:]:
        x, y, z = np.subtract(eye, target)
        cameras.append([float(np.arctan2(y, x)), float(np.arctan2(z, np.hypot(x, y)))])
    payload = dict(shape=SHAPE, pitch=PITCH, cameras=cameras,
                   scenes=[_capture(root/name) for name in names("test")])
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__MULTIVIEW__") != 1:
        raise ValueError("Missing gallery data marker")
    html = template.replace("__MULTIVIEW__", json.dumps(payload, separators=(",", ":"), allow_nan=False))
    if len(html.encode("utf-8")) >= 20_000_000:
        raise ValueError("Gallery exceeds 20 MB")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html, encoding="utf-8", newline="\n")
    print(f"{len(payload['scenes'])} test scenes, {output.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
