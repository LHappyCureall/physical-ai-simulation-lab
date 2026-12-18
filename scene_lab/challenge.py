"""Independent occupancy submissions for the local workshop challenge.

From the repository root, with a fresh output directory at each step:

    python -m scene_lab.challenge prepare reference/scene/dev runs/input dev
    python -m scene_lab.challenge baseline runs/input runs/submission dev
    python -m scene_lab.challenge grade reference/scene/dev runs/submission runs/grade dev

Share only runs/input with the solver. Each <scene>/input.npz contains seven
calibrated views. Replace baseline with any method that writes <scene>.npz
using np.savez_compressed(path, occupancy=grid). The grid must have boolean
dtype, XYZ axis order and the SHAPE, ORIGIN and PITCH in scene_lab.protocol.

Grade reads the withheld data from the original split. Its output contains
reference occupancy, so keep it separate from future solver inputs. The
"multi" result denotes the submitted grid, and "one" is always recomputed
by the evaluator. This workflow separates files. Solvers still run under
the caller's permissions.
"""
import argparse
from pathlib import Path
import shutil
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np

from . import evaluate
from .fusion import carve
from .protocol import COUNTS, ORIGIN, PITCH, SHAPE, names


def _inputs(root, split):
    paths = {name: Path(root)/name/"input.npz" for name in names(split)}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing input bundle: {path}")
    return paths


def prepare(source, dest, split):
    paths = _inputs(source, split)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for name, path in paths.items():
        (dest/name).mkdir()
        shutil.copyfile(path, dest/name/"input.npz")


def baseline(inputs, dest, split):
    paths = _inputs(inputs, split)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for name, path in paths.items():
        grid = carve(evaluate.frames(path, 7), ORIGIN, SHAPE, PITCH)
        np.savez_compressed(dest/(name+".npz"), occupancy=grid)
        print(name, int(grid.sum()), "occupied voxels", flush=True)


def load_candidate(path):
    """Accept one boolean NPY array inside the submitted NPZ. Never load pickle."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing scene submission: {path}")
    try:
        with ZipFile(path) as archive:
            if archive.namelist() != ["occupancy.npy"]:
                raise ValueError("expected exactly the key 'occupancy'")
            with archive.open("occupancy.npy") as raw:
                # Check shape and dtype before allocating from a submitted
                # header. Read only the known number of boolean bytes.
                version = np.lib.format.read_magic(raw)
                if version == (1, 0):
                    read_header = np.lib.format.read_array_header_1_0
                elif version in ((2, 0), (3, 0)):
                    # The bool-only header uses ASCII in both versions.
                    read_header = np.lib.format.read_array_header_2_0
                else:
                    raise ValueError(f"unsupported NPY version {version}")
                shape, fortran, dtype = read_header(raw)
                if shape != SHAPE or dtype != np.dtype(bool):
                    raise ValueError(f"expected bool XYZ {SHAPE}, received {dtype} {shape}")
                n = int(np.prod(SHAPE))
                data = raw.read(n+1)
                if len(data) != n:
                    raise ValueError("occupancy byte count disagrees with its shape")
                grid = np.frombuffer(data, dtype=bool).reshape(SHAPE, order="F" if fortran else "C")
                return np.ascontiguousarray(grid)
    except (BadZipFile, EOFError, OSError, ValueError, TypeError, RuntimeError, ZlibError) as exc:
        raise ValueError(f"Invalid scene submission {path}: {exc}") from exc


def grade(source, submission, dest, split):
    source, submission, dest = map(Path, (source, submission, dest))
    # A missing or malformed scene fails the submission. Validate the whole
    # split before creating a report, so a partial set cannot yield a score.
    paths = _inputs(source, split)
    candidates = {name: load_candidate(submission/(name+".npz")) for name in paths}
    dest.mkdir(parents=True, exist_ok=False)
    reports = []
    for index, (name, path) in enumerate(paths.items()):
        one = carve(evaluate.frames(path, 7)[:1], ORIGIN, SHAPE, PITCH)
        multi = candidates[name]
        predicted = evaluate.objects(multi)
        report, truth = evaluate.score(source/name, split, index, one, multi, predicted)
        folder = dest/name
        folder.mkdir()
        evaluate.write(folder/"objects.json", predicted)
        evaluate.write(folder/"metrics.json", report)
        np.savez_compressed(folder/"volumes.npz", one=np.packbits(one),
                            multi=np.packbits(multi), truth=np.packbits(truth))
        reports.append(report)
        print(name, report, flush=True)
    summary = evaluate.summarize(reports)
    evaluate.write(dest/"summary.json", summary)
    print(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for fn, args in [(prepare, ("source", "dest")), (baseline, ("inputs", "dest")),
                     (grade, ("source", "submission", "dest"))]:
        sub = commands.add_parser(fn.__name__)
        for arg in args:
            sub.add_argument(arg, type=Path)
        sub.add_argument("split", choices=tuple(COUNTS))
        sub.set_defaults(action=fn, fields=(*args, "split"))
    options = parser.parse_args()
    try:
        options.action(*(getattr(options, arg) for arg in options.fields))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
