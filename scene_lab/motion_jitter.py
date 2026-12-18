"""Post hoc depth sensitivity check on the same panels. No changes to the estimator."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np

from .motion_predict import predict
from .motion_score import compare, read, score

SEED = 117203
SIGMA_MM = 2.


def offsets():
    # One scalar per image. Unit is 0.1 mm, matching the RGB-D archive.
    return np.rint(np.random.default_rng(SEED).normal(0., SIGMA_MM*10, (24, 5))).astype(int)


def prepare(original, dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for i, bias in enumerate(offsets()):
            name = f"{i:03}.npz"
            with np.load(original/"inputs"/name) as inp:
                z = inp["depth"].astype(int)
                noisy = np.where(z > 0, np.clip(z + bias[:, None, None], 1, 65535), 0)
                np.savez(Path(tmp)/name, depth=noisy.astype(np.uint16),
                         rgb=inp["rgb"], K=inp["K"], T=inp["T"])
        predict(Path(tmp), dest)


def collect(original, dest, estimates, replay):
    if (replay/"complete.txt").read_text().strip() != "OK":
        raise ValueError("Incomplete PhysX response")
    dest.mkdir(parents=True, exist_ok=False)
    for file in (original/"truth.json", original/"probe.npz", estimates/"models.json",
                 estimates/"tracks.npz", replay/"replay.npz"):
        shutil.copyfile(file, dest/file.name)
    report = score(dest, "test")
    report.update(study="post hoc frame depth offset", sigma_mm=SIGMA_MM, seed=SEED,
                  offsets_tenths_mm=offsets().tolist())
    (dest/"sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                        newline="\n")


def verify(original, dest):
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)/"fresh"
        prepare(original, fresh)
        compare(read(fresh/"models.json"), read(dest/"models.json"))
        with np.load(fresh/"tracks.npz") as a, np.load(dest/"tracks.npz") as b:
            np.testing.assert_allclose(a["xyz"], b["xyz"], equal_nan=True, atol=1e-8, rtol=0.)
    with np.load(original/"probe.npz") as a, np.load(dest/"probe.npz") as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
    report = score(dest, "test")
    report.update(study="post hoc frame depth offset", sigma_mm=SIGMA_MM, seed=SEED,
                  offsets_tenths_mm=offsets().tolist())
    compare(report, read(dest/"sensitivity.json"))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original", type=Path)
    ap.add_argument("dest", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--pack", type=Path, nargs=2, metavar=("ESTIMATES", "REPLAY"))
    args = ap.parse_args()
    if args.estimate:
        prepare(args.original, args.dest)
    else:
        if args.pack:
            collect(args.original, args.dest, *args.pack)
        verify(args.original, args.dest)
