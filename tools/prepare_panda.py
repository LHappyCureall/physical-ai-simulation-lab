"""Generate the fixed-base Panda locally with the Isaac Sim 6.2 URDF importer."""
import argparse
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]


def convert(app, source, out):
    import omni.kit.app

    extensions = omni.kit.app.get_app().get_extension_manager()
    for extension in ("isaacsim.robot.schema", "isaacsim.asset.importer.urdf"):
        extensions.set_extension_enabled_immediate(extension, True)
    app.update()
    from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig

    settings = URDFImporterConfig(
        urdf_path=str(source),
        usd_path=str(out),
        ros_package_paths=[{"name": "franka_description", "path": str(source.parents[1])}],
        fix_base=True,
        merge_fixed_joints=False,
        allow_self_collision=False,
        run_asset_transformer=False,
        run_multi_physics_conversion=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    return Path(URDFImporter(settings).import_urdf()).resolve()


def validate(asset):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(asset.as_posix())
    if not stage or not stage.GetDefaultPrim():
        raise RuntimeError(f"No USD default prim in {asset}")
    prims = {p.GetName(): p for p in Usd.PrimRange(stage.GetDefaultPrim())}
    expected = {
        "panda_link0": UsdPhysics.ArticulationRootAPI,
        "panda_hand": UsdPhysics.RigidBodyAPI,
    }
    for name, schema in expected.items():
        if name not in prims or not prims[name].HasAPI(schema):
            raise RuntimeError(f"Missing {name} or {schema.__name__} in {asset}")
    required = {f"panda_joint{i}": UsdPhysics.RevoluteJoint for i in range(1, 8)}
    required.update({f"panda_finger_joint{i}": UsdPhysics.PrismaticJoint for i in (1, 2)})
    required["root_joint"] = UsdPhysics.FixedJoint
    for name, schema in required.items():
        if name not in prims or not prims[name].IsA(schema):
            raise RuntimeError(f"Missing {schema.__name__} {name} in {asset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "panda",
                        help="Local conversion cache, defaults to runs/panda")
    args = parser.parse_args()
    if not os.getenv("ISAAC_PATH"):
        parser.error("Run with the Isaac Sim SDK python.bat or python.sh launcher")
    source = (Path(os.environ["ISAAC_PATH"]) / "exts/isaacsim.asset.importer.urdf"
              / "data/urdf/robots/franka_description/robots/panda_arm_hand.urdf")
    if not source.is_file():
        raise FileNotFoundError(source)
    out = args.out.resolve()
    asset = out / source.stem / f"{source.stem}.usda"
    if asset.parent.exists() and not asset.is_file():
        parser.error("Incomplete conversion directory exists. Choose a fresh --out directory.")

    # Keep this script's flags out of Kit's configuration parser.
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "disable_viewport_updates": True})
    status = 1
    try:
        if not asset.is_file():
            asset = convert(app, source, out)
        validate(asset)
        print(f"PANDA_USD={asset}", flush=True)
        status = 0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
