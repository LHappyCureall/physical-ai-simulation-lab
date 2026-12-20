# V52 · Two changed pushes in the same layout

[Watch the recorded-state replay](../reference/continual/action-pair.mp4) · [Frame times and source checksums](../reference/continual/action-pair.json) · [V46 log](../reference/continual/paired/low/v46-018.json) · [V52 log](../reference/continual/paired/low/full-018.json)

[![V46 and V52 on the third push of low-friction layout 018](../reference/continual/action-pair.png)](../reference/continual/action-pair.mp4)

Both controllers place the target within 10 mm of the goal. The difference comes from moving a neighbor. In the V46 recording, the neighbor first crosses the 20 mm limit at tick 1613, during push three. The V52 recording uses one more push and stays within the limit.

| Controller | Pushes | Final target error | Peak neighbor drift | Joint result |
|---|---:|---:|---:|---|
| V46 baseline | 3 | 7.396 mm | 21.005 mm | Fail |
| V52 learned ranking | 4 | 7.376 mm | 15.334 mm | Pass |

This is an outcome-selected example. The [selection script](../continual_render.py) reads the paired evaluation by increasing case number and checks low before high friction for each number. It takes the first layout where V52 changed an executed command, V52 passed and V46 failed. Low 018 is the 37th pair inspected. This illustration cannot establish the average effect of learning or assign the result to either individual change.

## Reading the replay

The lower maps show the measured object poses and the target center's yellow trail. The small white ring marks the 10 mm goal. The larger rings show the 20 mm limits around the neighbors' starting centers. Each solid arrow shows the chosen nominal pusher command before the visual servo makes corrections. The dashed arrow on the V52 side shows the alternative that led the ranking in that same V52 state before the learned correction.

| V52 decision | Physics tick | Candidate index change | Command change |
|---|---:|---:|---|
| Push 2 | 641 | 2 → 6 | Planned travel drops from 118.8 to 77.5 mm. |
| Push 3 | 1268 | 6 → 2 | The start moves from 80.2 mm to −43.9 mm along world Y, switching sides of the target. |

Candidate indices are zero-based within a decision. The two controllers have their own observation histories. The original V52 candidate can differ from the command in the V46 recording. The numerical comparison uses only executed motion, with no simulated outcome assigned to a rejected candidate.

## Timing and provenance

The side images are fresh Isaac Sim renders of saved joint values and rigid poses. The renderer sets the articulated joint positions from `q`, assigns all three body transforms from `state`, updates kinematics and calls `world.render()`. After scene initialization it checks that the physics step counter remains fixed. It verifies joint and rigid-body readback and compares the reconstructed tool position to the logged `tcp`. No policy runs during rendering.

Isaac Sim 6.2.0-rc.14 rendered 239 V46 poses and 316 V52 poses with zero additional physics steps during playback. The largest tool-position discrepancies were 0.04284 mm and 0.04489 mm respectively. The published H.264 file decoded through its last frame. The PNG corresponds to video frame 287 when counting from zero.

The video samples the original 240 Hz clock every eight ticks and includes each exact final state. The shorter V46 view holds at tick 1901 while V52 continues to tick 2517. The maps, curves and camera views use the same time in each panel. Peak drift includes all physics ticks, even those between video samples. It is the greatest XY displacement from reset over both neighbors up to the displayed tick.

The [compositor](../tools/continual_replay_video.py) pauses both panels for 1.5 seconds at ticks 896 and 1520 so viewers can inspect pushes two and three. It holds the final comparison for three seconds. The 1920 × 1080 movie has 496 frames at 30 fps. The poster uses tick 1576. The displayed clock shows simulation time.

## Rebuild

Run selection with the usual [analysis environment](../requirements-world.txt). Rendering needs the same local Isaac Sim and Franka asset as the benchmark. Composition needs FFmpeg with libx264 and Segoe UI plus Consolas or the DejaVu fonts. Use a new working directory to preserve the published artifacts.

```powershell
$root = 'reference/continual'
$work = 'runs/continual-replay-new'
python continual_render.py $root --select
& 'C:/omninverse/python.bat' -B -u continual_render.py $root --out $work
if ($LASTEXITCODE -ne 0) { throw "Recorded-state rendering failed" }
python -m tools.continual_replay_video $root $work --out "$work/video"
```

The output JSON records the four input hashes, sample ticks, camera stream hashes, maximum tool-position discrepancies and MP4 and PNG hashes. For each camera stream the digest covers the concatenated hexadecimal SHA-256 hashes of the individual PNGs in clock order. Renderer and codec differences can change the pixel hashes across machines.
