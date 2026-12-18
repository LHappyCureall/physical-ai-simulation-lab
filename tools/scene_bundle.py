"""Bundle the 12 static test reconstructions as portable USDA collision meshes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from scene_lab.protocol import names, PITCH, ORIGIN
from scene_lab.surface import surface, load_grid, write_usda


def check_bundle(source, output, check=False):
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp, ZipFile(output, "r" if check else "x") as archive:
        for name in names("test"):
            grid = load_grid(source/name/"volumes.npz")
            path = Path(tmp)/(name+".usda")
            write_usda(path, *surface(grid, ORIGIN, PITCH))
            if check:
                if archive.read(path.name) != path.read_bytes():
                    raise ValueError(f"{name} export differs")
            else:
                archive.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
        if archive.namelist() != [name+".usda" for name in names("test")]:
            raise ValueError("Unexpected USD entries")
    print(output, "verified" if check else "written", output.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    check_bundle(args.source, args.output, args.check)
