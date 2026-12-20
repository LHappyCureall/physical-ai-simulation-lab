"""Package the offline lessons. Refresh the compact data from the Franka starter if requested."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from lessons.trials import METHODS, TICK, audit, record

ROOT = Path(__file__).resolve().parent
STARTER = ROOT.parent/"examples/franka-starter.zip"
DATA = ROOT/"lessons/data"
ARCHIVE = ROOT/"labs.zip"
FILES = ["README.md", "REUSE.md", "build.py", "__main__.py", "lab.py", "lessons/__init__.py",
         "lessons/probe.py", "lessons/rgbd.py", "lessons/rotation.py", "lessons/krylov.py",
         "lessons/adjoint.py", "lessons/mpc.py", "lessons/trials.py",
         "lessons/data/low-000.bin", "lessons/data/trials.json"]


def snapshot(starter):
    with ZipFile(starter) as package:
        meta = json.loads(package.read("trials.json"))
        blob = package.read("xy.bin")
    if hashlib.sha256(blob).hexdigest() != meta["motion_sha256"]:
        raise ValueError("The original 240 Hz positions have changed")
    layouts, offset = {}, 0
    example = goal = None
    for method in METHODS:
        for trial in meta["trials"][method]:
            key = trial["id"]
            stop = offset+TICK.size*trial["ticks"]
            trace = blob[offset:stop]
            offset = stop
            if method in layouts.setdefault(key, {}):
                raise ValueError("Duplicate layout")
            r = record(trace, trial["goal"])
            layouts[key][method] = dict(r, search_ms=trial["search_ms"])
            if method == "V48" and key == "low-000":
                example, goal = trace, trial["goal"]
    if offset != len(blob) or not example:
        raise ValueError("Incomplete starter export")
    reference = {k: [v[0], v[3]] for k, v in meta["check"].items()}
    totals, _ = audit(layouts, 20.)
    for name, (count, _, timing) in totals.items():
        if [count, round(timing, 2)] != reference[name]:
            raise ValueError("Recomputed data disagree with starter")
    info = dict(hz=240, source_motion_sha256=meta["motion_sha256"],
                paired_sha256=meta["paired_sha256"], reference=reference,
                example_sha256=hashlib.sha256(example).hexdigest(), example_goal_m=goal, layouts=layouts)
    return {"trials.json": (json.dumps(info, allow_nan=False, indent=2)+"\n").encode(),
            "low-000.bin": example}


def members():
    names = FILES.copy()
    for i in range(1, 8):
        matches = list(ROOT.glob(f"{i:02d}-*.md"))
        if len(matches) != 1:
            raise ValueError(f"Expected one Markdown lesson for {i}")
        names.append(matches[0].name)
    files = {name: (ROOT/name).read_bytes() if name.endswith(".bin") else
             (ROOT/name).read_text(encoding="utf-8").encode("utf-8") for name in sorted(names)}
    # Inside an extracted archive the license sits next to this script.
    license_file = ROOT/"LICENSE" if (ROOT/"LICENSE").is_file() else ROOT.parent/"LICENSE"
    files["LICENSE"] = license_file.read_text(encoding="utf-8").encode("utf-8")
    return dict(sorted(files.items()))


def build(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in files.items():
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--refresh", action="store_true", help="Recompute data from examples/franka-starter.zip")
    options.add_argument("--check", action="store_true", help="Compare packaged members to lesson sources")
    args = cli.parse_args()
    if args.refresh:
        DATA.mkdir(exist_ok=True)
        for name, content in snapshot(STARTER).items():
            (DATA/name).write_bytes(content)
    files = members()
    if args.check:
        with ZipFile(ARCHIVE) as z:
            if z.namelist() != list(files) or any(z.read(k) != v for k, v in files.items()):
                raise ValueError("Stale labs.zip. Run build.py")
        if STARTER.exists():
            for name, content in snapshot(STARTER).items():
                if name.endswith(".json"):
                    current = json.loads(files["lessons/data/"+name])
                    source = json.loads(content)
                    # Allow final-bit differences in platform math libraries.
                    for doc in (current, source):
                        for pair in doc["layouts"].values():
                            for row in pair.values():
                                for field in ("goal_mm", "peak_mm", "last_mm"):
                                    row[field] = round(row[field], 8)
                    if current != source:
                        raise ValueError("Stale measured summaries")
                elif files["lessons/data/"+name] != content:
                    raise ValueError("Stale measured trace")
        print(f"PASS  {len(files)} archive members match source")
    else:
        ARCHIVE.write_bytes(build(files))
        print(f"Built {ARCHIVE.name}   {ARCHIVE.stat().st_size} bytes")


if __name__ == "__main__":
    main()
