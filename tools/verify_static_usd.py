"""Load every exported collision mesh in Isaac Sim and check its topology and schema."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from zipfile import ZipFile

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    file = ap.parse_args().archive.resolve()
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False))
    code = 1
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
        from scene_lab.protocol import names
        with TemporaryDirectory() as tmp, ZipFile(file) as archive:
            for name in names("test"):
                usd = Path(tmp)/(name+".usda")
                usd.write_bytes(archive.read(usd.name))
                stage = Usd.Stage.Open(str(usd))
                root = stage.GetDefaultPrim()
                mesh = UsdGeom.Mesh(root)
                if (not mesh or not root.HasAPI(UsdPhysics.CollisionAPI)
                        or UsdPhysics.MeshCollisionAPI(root).GetApproximationAttr().Get() != "none"
                        or UsdGeom.GetStageUpAxis(stage) != "Z"
                        or UsdGeom.GetStageMetersPerUnit(stage) != 1.):
                    raise ValueError(name)
                points = np.asarray(mesh.GetPointsAttr().Get())
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                np.testing.assert_array_equal(mesh.GetFaceVertexCountsAttr().Get(), np.full(len(faces), 3))
                if not np.isfinite(points).all() or faces.min() < 0 or faces.max() >= len(points):
                    raise ValueError(name)
                print("Loaded", name, len(points), len(faces))
                del mesh, root, stage
        print("Verified all 12 USD files")
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
