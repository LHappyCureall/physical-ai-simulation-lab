# V9–V10 · Multi-view reconstruction and physical verification

[Interactive viewer](../reference/scene/index.html) · [Four synchronized tests](../reference/scene/probes.mp4) · [Static USD meshes](../reference/scene/meshes.zip) · [Frozen protocol](SCENE_PROTOCOL.md) · [中文说明](README.zh-CN.md)

**Question.** If a 3D reconstruction looks right from two new camera poses, can a physical object actually use it?

We took the idea of testing a world through use from [3DSceneBench](https://github.com/PranaLabs/3DSceneBench) and built an independent Isaac Sim experiment. The benchmark here evaluates binary scene occupancy and four specific physical interactions. It uses privileged calibrated depth, synthetic workstations and scripted tests. There is no official leaderboard result or full-room coding-agent submission.

## V9 · What seven cameras recovered

![A closed cabinet whose internal shelves cannot be inferred from exterior observations](../reference/scene/reconstruction.png)

Each of 16 workstations contains six rotated objects. Four scenes are for development. The [algorithm and criteria were committed](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/e4766ad) before acquiring the other twelve. All 12 test scenes appear below and in the viewer. None was replaced. Across the two splits there are 144 RGB-D frames at nine calibrated poses per scene.

| Twelve-scene mean | First oblique | Six obliques and overhead |
|---|---:|---:|
| Volume IoU | 0.184 | 0.459 |
| Boundary F1 within 16 mm | 0.525 | 0.931 |
| Volume IoU in the regions of unfamiliar shape families | 0.267 | 0.889 |
| Silhouette IoU across withheld poses | 0.615 | 0.974 |

The primary volume difference is **+0.276**, with a paired scene-bootstrap 95% interval of **+0.258 to +0.294**. All 12 differences were positive. The interval measures variation across these 12 layouts under one scene generator. It cannot quantify transfer to other domains.

- **Inputs.** The [carver](../scene_lab/fusion.py) rules out free space along calibrated rays. There are no shape templates, segmentation labels or object counts in its inputs. It returns a grid even when object separation fails. RGB is available for inspection.
- **Instances.** The [component fitter](../scene_lab/evaluate.py) returned 72 candidates. All 72 matched within the planar distance gate. Matching uses the reference locations after fitting and gives no credit for category recognition. The 24 extra instances comprise four each of six shape families absent from development.
- **Camera placement.** Supplemental analysis found 0.339 volume IoU from overhead alone and 0.451 from all six obliques. The preselected comparison changes both view count and placement.
- **Failure.** The cabinet in `test_00` looks plausible from outside while its closed compartments appear mostly solid in the recovered volume. Mean local IoU was 0.291 for cabinets, 0.362 for drawers, 0.868 for open bins and 0.876 for tools. A good outer contour leaves internal geometry unresolved.

[Geometry scores](../reference/scene/test/summary.json) · [Additional camera and local-shape diagnostics](../reference/scene/test/diagnostics.json) · [First test case](../reference/scene/test/test_00/)

## V10 · Direct contact with the scene mesh

The [surface extractor](../scene_lab/surface.py) merges coplanar cell faces and triangulates the boundary. Adjacent voxels that meet only along edges can produce non-manifold contacts. The archive contains static, untextured Z-up collision meshes for all twelve seven-view reconstructions. Each was reopened and schema-checked in Isaac Sim.

For the [physical test](../scene_lab/mesh_probe.py) we use these same triangles as static PhysX colliders, without rebuilding the bin from a template. The evaluator gives each branch the same release at the true bin centre and rim-relative height. Only `test_03` passed with one oblique camera.

| Full-scene collider | Ball settled inside at expected height |
|---|---:|
| Voxelized reference | 12/12 |
| One oblique view | 1/12 |
| Seven views | 12/12 |

The ball settled at 44 mm in all seven-view cases. A 13 mm base becomes two 8 mm cells, giving 16 mm plus the 28 mm radius. The frozen acceptance band is 41 ± 6 mm. A missing bin would leave the ball at 28 mm on the support plane and fail. This is a centered drop with a known task location. The remaining three mechanisms require a separate test.

## V10 · Matched mechanisms with hidden faults

[![Four paired physical trials at 1.67 seconds in test_00](../reference/scene/probes.jpg)](../reference/scene/probes.mp4)

The evaluator supplies the object class and associations after the geometry fit. It transfers the measured outer dimensions to a mechanism with fixed topology and known joints. The development correction reduced mean absolute extent error on the 48 test fixtures from 8.75 to 1.97 mm. Each trial starts in an isolated, canonical pose. Joint types, controllers and clearance in the original layout are outside the scope of this track.

| Measured outcome, mean over 12 layouts | Reference | Recovered dimensions | Faulty twin |
|---|---:|---:|---:|
| Drawer travel | 205.36 mm | 205.31 mm | 62.74 mm |
| Door opening | 82.00° | 82.00° | 24.00° |
| Ball centre at rest | 41.00 mm | 41.00 mm | 198.00 mm |
| Block distance from target | 0.21 mm | 0.22 mm | 250.00 mm |

All 48 reference fixtures and all 48 fixtures built from recovered dimensions completed all three stages. All 48 faulty twins failed at least one stage. This is evidence for detecting the four injected faults. It does not establish that a vision model can infer the internal joints or diagnose arbitrary faults. The video shows test scene 00 at half speed, with four actual RTX cameras sampling every fourth physics tick. The other eleven scenes have complete pose recordings.

[Per-trial stage scores](../reference/scene/test/function.json) · [Joint probes](../scene_lab/hinges.py) · [Payload probes](../scene_lab/implements.py) · [Raw mesh trajectories](../reference/scene/test/mesh.npz) · [Fixture trajectories](../reference/scene/test/traces.npz)

## Reproduce without a simulator

Run commands from the repository root with Python 3.12. The quick audit checks file hashes, object fits, volume overlap, physical outcomes and stored summaries. The full audit repeats reconstruction, checks withheld silhouettes, reruns the extra camera subsets and regenerates the exported meshes.

```powershell
python -m pip install -r requirements.txt
python -m scene_lab.audit reference/scene
python -m scene_lab.audit reference/scene --full
python -m scene_lab.surface reference/scene/test/test_00/volumes.npz runs/test_00.usda
```

The per-scene `input.npz` holds seven views. `held.npz` holds the other two. Use `scene_lab.evaluate.frames(path, 7)` to decode the input. `oracle.json` stores reference primitives and poses. `objects.json` stores predicted XY, yaw modulo π, raw and calibrated sizes. `volumes.npz` stores big-bit-order packed C-order XYZ arrays named `one`, `multi` and `truth`. Dimensions and units are defined in [protocol.py](../scene_lab/protocol.py).

## Evaluate another reconstruction algorithm

Use fresh destinations. Distribute only the prepared input directory. Replace the middle command with a solver that emits one `<scene>.npz` per scene using `np.savez_compressed(path, occupancy=grid)`. Its grid must have boolean dtype and shape (270, 180, 70) in XYZ order. A missing or malformed file rejects the submission. A well-formed empty scene can be scored.

```powershell
python -m scene_lab.challenge prepare reference/scene/dev runs/input dev
python -m scene_lab.challenge baseline runs/input runs/submission dev
python -m scene_lab.challenge grade reference/scene/dev runs/submission runs/grade dev
```

The [submission grader](../scene_lab/challenge.py) recomputes the baseline and all matches. It also writes the files needed for the physical tests. Use `test` in place of `dev` in paths and split arguments for a frozen candidate. The public repository includes the answers for reproducibility. File separation is a workflow convention and provides no process isolation. For a blind comparison, retain the reference directory on the evaluator's machine and generate a new split before sharing inputs.

## Regenerate with Isaac Sim

The recorded runs used Isaac Sim 6.2.0-rc.14 on an RTX 4090 with CPU PhysX. Supply the SDK folder as `ISAAC_SIM_ROOT`. Use the separate analysis Python for scoring and packaging. The following commands use new directories. When evaluating an external submission, set `$pred` to the graded directory and skip capture and reconstruction.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$pred = 'runs/reconstruction'
& $kit -B -u scene_run.py capture test --out runs/views
python -m scene_lab.evaluate runs/views $pred test
python -m scene_lab.diagnostics $pred test
& $kit -B -u scene_run.py physics test --predictions $pred --out runs/fixtures --film
& $kit -B -u scene_run.py mesh test --predictions $pred --out runs/mesh
Copy-Item -LiteralPath runs/fixtures/traces.npz,runs/mesh/mesh.npz -Destination $pred
python -m scene_lab.results $pred test
```

Every successful SDK task writes `complete.txt` to its run directory. The optional exports below use the full internal run with camera files. The film needs FFmpeg with libx264. Open the resulting HTML locally in a modern browser with DecompressionStream support.

```powershell
python -m tools.multiview_gallery $pred runs/index.html
python tools/probe_film.py runs/fixtures runs/probes.mp4
python tools/scene_figure.py $pred runs/reconstruction.png
python -m tools.scene_bundle $pred runs/meshes.zip
& $kit -B -u tools/verify_static_usd.py runs/meshes.zip
```

`traces.npz` has axes scene, task, variant, time, pose. `mesh.npz` has scene, mesh source, time, pose. Each trajectory includes 361 XYZ and XYZW samples, from 0 to 3 s at 120 Hz. The four tasks read the moving drawer, the door hinge body, the dropped ball and the free block respectively. The solver never scores its own drive commands.
