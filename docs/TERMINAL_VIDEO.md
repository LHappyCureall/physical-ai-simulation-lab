# V56 · How Franka uses its last two pushes

[108-layout comparison](TERMINAL_RESULTS.md) · [Training and qualification](TERMINAL_LEARNING.md) · [Reproduction guide](TERMINAL_REPRODUCE.md)

These four films show Isaac Sim experiments. Two replay stored states from both controllers side by side. Two use the side camera captured during V56 execution. All show the same task. The yellow target must finish within 10 mm of its goal, and each neighbor must remain within 20 mm of its starting center at every 240 Hz physics tick.

In the [full study](TERMINAL_RESULTS.md), V56 gained six placements and lost eleven against V46. It passed 58/108 layouts, compared with 63/108 for V46. The side-by-side clips deliberately show one gain and one loss. They illustrate individual decisions and cannot estimate the overall effect of changing the policy.

## A placement gained · Low 013

[![V56 changes the starting point of the final push on Low 013](../reference/terminal/action-pair.png)](../reference/terminal/action-pair.mp4)

[Watch the replay](../reference/terminal/action-pair.mp4) · [Timing and source hashes](../reference/terminal/action-pair.json) · [V46 decisions](../reference/terminal/paired/low/v46-013.json) · [V56 decisions](../reference/terminal/paired/low/full-013.json)

On push three, V46 moves a neighbor while V56 advances the yellow object. After push four, both still need a correction. V46 is 32.94 mm from the goal and V56 is 29.55 mm away. On the last push V56 switches from candidate 3 to candidate 4. The new nominal stroke starts **7.0 mm** away from the previous proposal and keeps its endpoint. V56 finishes 1.19 mm from the goal. The two policies already had distinct trajectories before that last decision.

| Controller | Pushes | Final error | Maximum neighbor drift | Result |
|---|---:|---:|---:|---|
| V46 | 5 | 25.39 mm | 11.97 mm | Fail |
| V56 | 5 | 1.19 mm | 8.69 mm | Pass |

## A placement lost · High 012

[![Franka uses its remaining push on High 012 while V46 has stopped](../reference/terminal/regression-pair.png)](../reference/terminal/regression-pair.mp4)

[Watch the replay](../reference/terminal/regression-pair.mp4) · [Timing and source hashes](../reference/terminal/regression-pair.json) · [V46 decisions](../reference/terminal/paired/high/v46-012.json) · [V56 decisions](../reference/terminal/paired/high/full-012.json)

After three pushes, V46 is 22.00 mm from the goal and V56 is 29.11 mm away. On push four V46 places the target. V56 changes its own first choice from a target push to a push on the red neighbor, leaving 29.27 mm to cover. Its final push brings the target to 11.07 mm, **1.07 mm outside tolerance**. Both keep neighbor drift within bounds.

| Controller | Pushes | Final error | Maximum neighbor drift | Result |
|---|---:|---:|---:|---|
| V46 | 4 | 6.48 mm | 16.93 mm | Pass |
| V56 | 5 | 11.07 mm | 16.13 mm | Fail |

### What the arrows show

The lower maps show measured object poses. The yellow line follows the target center, the small white ring marks the goal tolerance and the larger rings mark the neighbors' displacement limits. Each white arrow shows the nominal pusher command before servo corrections.

The magnified inset compares two commands **within the same V56 decision**. Orange shows the original choice before rescoring and mint shows the selected command. Both use the same XY scale within that inset. Candidate indices start at zero. A rejected candidate has no measured outcome here. The separate V46 run has its own sequence of camera observations and commands.

### How the paired replays were made

The [selector](../terminal_render.py) scans the paired records by increasing case number, low before high on ties. For each direction, it takes the first case with a changed V56 first command and a joint outcome that differs from V46. Changing a queue's later commands alone does not qualify. The selector checks feasible costs before and after rescoring, compares the chosen first command with the action log and verifies the reset, goal, masses, inertias and friction across both runs.

The [renderer](../terminal_render.py) reads measured joint positions from `q` and three rigid transforms from `state`. At each selected tick it sets the scene poses, updates forward kinematics, refreshes the side camera and verifies joint, object and tool-position readback. After scene initialization the physics clock stays fixed. The controller never runs in this rendering step.

The [compositor](../tools/terminal_replay_video.py) samples both sides every eight recorded ticks and includes each exact final state. When one run ends first its view holds at that endpoint. Curves include all intervening physics samples. Both panels pause together for 1.5 seconds to inspect each command change and hold the final result for three seconds. The displayed clock tracks the simulation time.

| Replay | Pause ticks | Poster tick | Output at 1920 × 1080, 30 fps |
|---|---|---:|---:|
| Low 013 | 2784 | 2840 | 530 frames · 17.67 s |
| High 012 | 2152 and 2776 | 2832 | 574 frames · 19.13 s |

The two renders used 1,499 recorded poses with zero additional physics ticks during playback. The maximum tool-position discrepancy was 0.046 mm for Low 013 and 0.060 mm for High 012, rounded to 0.001 mm. Both H.264 files decoded through their last frames. The posters match video frames 400 and 444 respectively, counting from zero.

## Original side-camera recordings · Low 000 and High 000

The original camera films follow the first paired layout on each surface regardless of outcome. The large view is the V56 side camera captured during the run at 15 fps. The overhead view holds the most recently acquired RGB-D observation. The V46 comparison curve comes from its own measured run. The contact-class bars are model scores for zero, one or multiple contact onsets. Both films include a final three-second hold.

| Studio film | V46 error / drift | V56 error / drift | Outcome |
|---|---:|---:|---|
| [Low 000 video](../reference/terminal/low-pair.mp4) · [Poster](../reference/terminal/low-pair.png) | 9.00 / 17.06 mm | 3.82 / 10.94 mm | Both pass |
| [High 000 video](../reference/terminal/high-pair.mp4) · [Poster](../reference/terminal/high-pair.png) | 9.19 / 39.56 mm | 15.74 / 19.32 mm | V46 exceeds the neighbor limit. V56 misses the goal. |

Neither recording includes a V56 first-command change during rescoring. These are useful checks on sensing and execution independent of the outcome-selected replays.

## Reproduce the films

Run from the repository root. Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264 and either Segoe UI plus Consolas or the DejaVu fonts. Set the launcher for the local [Isaac Sim and Franka installation](PANDA.md). Use fresh working directories to keep the archived videos intact.

### Reconstruct the two paired replays

The selection commands run without Isaac Sim. The next step requires the simulator to render the saved poses. The analysis interpreter then composes the movie, PNG and JSON. Each JSON records four source hashes, sample ticks, tool-position checks, camera-stream hashes and output checksums. Camera-stream hashes use the ordered, concatenated hexadecimal SHA-256 hashes of the rendered PNGs. Renderer and codec differences may change the pixel hashes across machines.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/terminal'
$work = 'runs/v56-replay-new'
foreach ($direction in 'gain','loss') {
    python terminal_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u terminal_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.terminal_replay_video $root "$work/$direction" --out "$work/video"
}
```

### Recreate the original camera films

The individual side-camera JPEGs are transient. The archive retains the encoded studio films, the original RGB-D frames and the trajectories. If the original `paired/<split>/frames` folders are available in a working copy, run [the studio encoder](../tools/terminal_video.py) there directly. Otherwise collect a fresh first pair with `--studio` using the commands below. This last procedure runs physics and both controllers again, so measurements may vary. The full benchmark uses the [complete capture schedule](TERMINAL_REPRODUCE.md).

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v56-studio-new'
$model = 'reference/terminal/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u terminal_franka.py --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Studio capture failed for $split" }
    python -m tools.terminal_video $studio $split
}
```
