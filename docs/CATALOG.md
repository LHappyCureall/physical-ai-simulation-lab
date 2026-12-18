# Asset workbench

Design one rigid object and export the same geometry to USD and URDF. This independent implementation follows the three template categories in the [Prana Labs playground](https://pranalab.ai/upload). All geometry, inertia calculations and preview code here are local.

![Worktable with individual feet, four legs, two apron rails and a tabletop](catalog.png)

## Edit a body

From the repository root, run the editor with stock Python 3.12.

```powershell
python -m asset_lab.catalog --serve
```

Open [the local editor](http://127.0.0.1:8731/). Drag or use the arrow keys to orbit. Scroll to zoom. Toggle **Colliders** to outline the boxes, then move **Exploded view** to see their arrangement. Downloads always contain the assembled body. **Save recipe** includes a text command argument, part geometry and derived mass properties as JSON.

The server binds only to IPv4 loopback. It serves the page and calculates the two exports in memory. There are no external assets or network services. Stop with Ctrl+C.

## Recreate assets at the command line

```powershell
python -m asset_lab.catalog --all --out runs/catalog
python -m asset_lab.catalog --brief "crate width=0.65 depth=0.42 height=0.4 mass=5" --out runs/custom
```

Each command writes a `.usda` and a `.urdf` per selected template, replacing matching names in the output directory. The brief takes one template key and optional numeric assignments in any order. It supports explicit dimensions and mass only. The generator uses no uploaded references or language model.

| Template | Width × depth × height (m) | Mass (kg) | Boxes | Shape |
|---|---|---:|---:|---|
| `crate` | 0.58 × 0.38 × 0.32 | 3.6 | 7 | Hollow interior, two inset lips |
| `worktable` | 1.36 × 0.72 × 0.84 | 32 | 11 | Four feet, open underside |
| `shelving` | 0.96 × 0.42 × 1.58 | 26 | 7 | Four open bays |

## Physical assumptions

- Width, depth and height follow X, Y and Z. Each dimension accepts 0.15–3 m and mass accepts 0.1–500 kg. The centered footprint rests at Z = 0. The simulation supplies the floor.
- Each USD contains a dynamic `/Asset` body with child box colliders. The URDF contains a single `base_link`. Import with a floating base for free motion. Both files use identical collision and visual boxes.
- A single density distributes the requested mass over the solid parts. Colours are cosmetic. The generator computes inertia in kg m² about the center of mass via the parallel-axis theorem. Reflection symmetry about the two vertical center planes makes the tensor diagonal.
- The orthographic preview renders the box geometry in the browser. It does not run a physics engine. Check contact materials, payload, stability and integration settings in the target simulator for each custom configuration.

## Check the generator

```powershell
python -m unittest discover -s tests -p test_catalog.py -v
```

Tests cover edge dimensions, part overlap, floor height, input validation, cross-format agreement and an independent volume integration of the moments. To exercise the browser with the editor running, use `node tests/catalog_preview.cjs` with Playwright and Chromium installed.

## Isaac Sim drop and containment test

The [drop test](../asset_lab/drop.py) writes the six files above, loads all three USDs by reference into one fresh Isaac Sim world and checks their rigid bodies and collider counts. The URDFs receive structural checks only. The run adds a flat ground plane and applies static friction 0.65, dynamic friction 0.48 and restitution 0.08 to the assets and ball. These material overrides belong to the test scene.

The three bodies start 50 mm above the ground. A separate 42 g sphere of radius 20 mm starts at a height of 600 mm over the crate opening. All four bodies fall freely in the same 3 s trial. The tensor recording contains 361 samples including the initial state, with positions in meters, XYZW quaternions and linear and angular velocities at 120 Hz. The containment calculation rotates the ball into the moving crate frame.

| Body | Peak downward speed | Result in the recorded run |
|---|---:|---|
| Crate | 0.981 m/s | Settled upright |
| Worktable | 0.981 m/s | Settled upright |
| Shelving | 0.981 m/s | Settled upright |
| Ball | 3.352 m/s | Center settled 37.60 mm above the crate origin |

The expected ball height is the 17.6 mm base thickness plus the 20 mm radius. Maximum clearance after peak descent was 2.15 mm for the ball. Over the last 60 samples the audit requires less than 3 mm support error and 15 mm/s speed for each body. It also checks template drift, tilt and spin, ball clearance inside the rails, measured masses, the exported files, the trajectory digest and the recomputed summary. This single trial covers the default sizes and a centered payload.

Use a fresh directory for a new run. The second command also works on a saved directory without Isaac Sim.

```powershell
& "$env:ISAAC_SIM_ROOT\python.bat" -B asset_run.py catalog --out runs/drop_trial
python -m asset_lab.drop runs/drop_trial
```
