# Franka Panda setup

The contact experiment uses the fixed-base Panda with a hand and two fingers. The simulator reads the robot from a local USD file. Kinematics and rate limits come from the same model in the Isaac Sim 6.2 distribution. The repository excludes vendor meshes, converted robots and machine-specific USD metadata.

## Prepare the asset once

Use the Isaac Sim 6.2 standalone SDK with the bundled URDF importer. From the repository root in PowerShell, set the SDK location and run the conversion.

```powershell
$env:ISAAC_SIM_ROOT = 'C:\path\to\isaac-sim'
$kitPython = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kitPython -B -u .\tools\prepare_panda.py
```

The source package is `exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description` under the SDK. It needs `robots/panda_arm_hand.urdf` and the accompanying visual and collision meshes. The importer resolves `package://franka_description/` locally. It keeps fixed frames and creates a fixed base. The script checks the default prim, the articulation root, the hand, the fixed root joint, seven arm joints and two prismatic finger joints before printing `PANDA_USD=...`.

The default output is `runs/panda/panda_arm_hand/panda_arm_hand.usda`. An existing file there is checked and reused. For another location, pass `--out` with a new cache directory and set `PANDA_USD` to the printed file path. Keep the complete asset directory together.

If you already have a converted version of this robot, skip conversion and point directly to its USD file.

```powershell
$env:PANDA_USD = 'C:\path\to\panda_arm_hand.usda'
```

The scene prefers `PANDA_USD`, then the project cache, then the legacy local test-tube-pouring cache in the SDK. The same arm-and-hand URDF remains required for inverse kinematics.

## Check the controller

The IK module reads joint limits and link transforms from the installed URDF. It expects the target in the `panda_link0` frame, a downward-facing hand, a yaw in radians and the tool offset in metres along the local hand Z axis. The update uses damped least squares with a joint-limit margin. The simulation controller separately limits the change in joint targets using URDF rates. Reaching a joint limit can prevent exact Cartesian tracking.

For a CPU-only kinematic check, set `ISAAC_SIM_ROOT` as above and use a Python interpreter with NumPy and SciPy.

```powershell
python -c "from probe_push.franka_ik import *; q=ik(qhome,[.45,0,.111],0,.155); print(hand_jacobian(q,.155)[0])"
```

The expected tool position is approximately `[0.45, 0, 0.111]` metres. Kinematic agreement alone does not establish contact. Inspect the hand-block pair impulses in the simulated trials to verify force transfer.
