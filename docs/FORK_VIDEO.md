# V68 · The last two pushes

[Fourth-push experiments](FORK_BRANCH.md) · [Continuation search](../fork_lab/search.py) · [Replay selector](../fork_render.py) · [Comparison graphics](../tools/fork_replay_video.py) · [Studio graphics](../tools/fork_video.py)

The yellow target must finish within **10 mm** of the goal. Both neighbors must stay within **20 mm** of their starting centers throughout the trial. The budget is five pushes including the probe. Each result below lists final target error / maximum neighbor displacement in millimeters.

## One fifth push reaches the goal and another falls short

| Layout | V46 error / drift | V68 error / drift | Files |
|---|---:|---:|---|
| West 005 · gain | 16.63 / 20.07 | **9.69 / 19.52** | [Video](../reference/fork/action-pair.mp4) · [Poster](../reference/fork/action-pair.png) · [Evidence](../reference/fork/action-pair.json) |
| High 002 · loss | **8.17 / 15.92** | 15.71 / 16.59 | [Video](../reference/fork/regression-pair.mp4) · [Poster](../reference/fork/regression-pair.png) · [Evidence](../reference/fork/regression-pair.json) |

**West 005.** After push four [V68](../reference/fork/paired/west/full-005.json) had slightly more target error than [V46](../reference/fork/paired/west/v46-005.json), 27.97 versus 27.17 mm. Its peak neighbor displacement was only 11.95 mm compared with V46's 17.30 mm. On the final push V46 exceeded the drift limit at tick 2834 and missed the goal. V68 finished with 0.31 mm to spare on target error and 0.48 mm to spare on drift.

The V68 search tested 175 follow-up rays across seven candidate states. All 25 rays cleared the geometric check at the selected predicted state. The staging cost changed the winning fourth command from queue 0 to queue 5 on the same candidate pool, shifting the start by 35.70 mm. Its two-push forecast initially put the target 18.58 mm from the goal. After fresh RGB-D feedback the controller kept the planned fifth-push start, moved its endpoint by 12.45 mm and forecast 12.80 mm. The measured error was smaller still.

**High 002.** The [V68 plan](../reference/fork/paired/high/full-002.json) also tested 175 rays. Its selected fourth action left 14 of 25 approaches clear in the predicted state. Final reranking changed the fourth command, but removing only the staging cost leaves the same selection. This two-push forecast initially predicted 8.05 mm of final error. After push four left 24.66 mm of measured error, none of the three feasible finalists in the new search forecast a center within 10 mm. Replanning shifted the fifth-push start by 25.51 mm and endpoint by 33.09 mm from the queued continuation. The revised forecast was 13.68 mm and the measured outcome was 15.71 mm. [V46](../reference/fork/paired/high/v46-002.json) started the last push with 24.05 mm of error and reached the goal.

## Reading the comparison

The [selector](../fork_render.py) checks the 108 paired layouts for one V68 gain and one loss against V46. It prefers cases where both arms are still outside the goal and within the neighbor limit after push three, both use push five, and V68 tests continuations at push four. A changed fourth command after reranking breaks ties within that group. Next come V68 fifth pushes with continuation search, then any V68 fourth push, then any discordant result. Within each priority the selector orders by layout number, then Low, High, West and East.

Both examples met the highest selection priority. The [full benchmark](FORK_RESULTS.md) had 12 gains and nine losses. These two cases illustrate the behavior of the search and carry no additional statistical weight.

Each comparison is a **recorded-state replay**. The panels follow separate executions with a common nominal reset, object properties and goal. The white arrows show nominal commands. A dashed arrow shows a proposal that V68 changed. On push one this is the original probe. On subsequent pushes it is the first command of the cheapest feasible queue by base cost. The Before and Selected inset compares these two commands. The fifth-push start and endpoint shifts above use a separate reference, the command previously queued during push four. Live RGB-D corrections can alter the executed motion. The curves include every physics tick.

* On push four V68 can test a grid of 25 follow-up rays on each of several predicted states. The caption reports how many rays were tested across those states. It also gives the number of clear approaches on a separate 25-ray check after the selected fourth push. These are geometric predictions. The robot obtains a fresh observation before choosing push five.
* The selected yaw adjustment acts on the predicted target orientation. The displayed last-push error is the model's XY forecast before execution. The result and the error curves use the measured physical trajectory.
* Each JSON file records the selected queue and the lowest-cost queue after subtracting the fourth-push staging cost from a fixed set of verified plans. A changed command in that comparison indicates a ranking effect. It cannot establish what would have happened under another command. The [V65 intervention study](FORK_BRANCH.md) separately executed alternatives on historical development failures.

## Rendering checks

Isaac Sim reads the nine recorded joint positions and three rigid body poses for each camera sample. It checks the readback and tool center, then renders with zero extra physics steps. Both views follow one clock sampled every eight ticks from 240 Hz, with each exact endpoint included. The shorter trace holds its last pose. The films pause together for 1.5 seconds during each of the last two V68 pushes and end with a three-second result.

| Film | Pause ticks | Poster tick / frame | Rendered poses | Maximum tool error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| West 005 | 2160 and 2784 | 2840 / 445 | 790 | 0.04563 mm | 575 · 19.17 s |
| High 002 | 2152 and 2776 | 2832 / 444 | 788 | 0.04633 mm | 574 · 19.13 s |

Both 1920 × 1080 H.264 films decoded completely. The renderer verified 1,578 poses in total. The decoded poster frames differed from the corresponding PNGs by less than 1.28 intensity levels per channel on average. Tick and frame numbers start at zero.

## Original side camera

The first layout in every family is recorded regardless of outcome. The main camera follows V68 during execution. The inset uses the latest available RGB frame from the depth camera, and V46's curve comes from the separate baseline trial. The plotted forecast and measured traces use distinct colors. At 15 fps a three-second hold adds 45 frames after the last camera sample.

| Layout | V46 error / drift | V68 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 6.43 / 17.34 | 8.65 / 17.58 | 241 | [Video](../reference/fork/low-pair.mp4) · [Poster](../reference/fork/low-pair.png) |
| High 000 | 1.26 / <0.01 | 5.77 / <0.01 | 241 | [Video](../reference/fork/high-pair.mp4) · [Poster](../reference/fork/high-pair.png) |
| West 000 | 22.39 / 17.41 | 47.81 / 33.98 | 165 | [Video](../reference/fork/west-pair.mp4) · [Poster](../reference/fork/west-pair.png) |
| East 000 | 56.64 / 13.09 | 86.56 / 15.10 | 124 | [Video](../reference/fork/east-pair.mp4) · [Poster](../reference/fork/east-pair.png) |

V68 tested 175 continuation rays on push four in both Low and High, then used all five pushes. Both controllers passed. [West 000](../reference/fork/paired/west/full-000.json) stopped after the third V68 push when a neighbor exceeded its limit. In [East 000](../reference/fork/paired/east/full-000.json), the planner found no verified plan within its predicted drift limit after push two. The latter two recordings therefore end before a fourth-push search. All four 1600 × 900 H.264 films decoded completely. Their frame counts match the recorded studio clocks plus the final hold.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and a [local Isaac Sim launcher](PANDA.md). Run the following commands from the repository root. Choose fresh working directories. Selection and encoding run in ordinary Python. Only Isaac Sim reconstructs the camera views.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/fork'
$work = 'runs/v68-replay-new'
foreach ($direction in 'gain','loss') {
    python fork_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u fork_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.fork_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original side-camera JPEGs are temporary. If retained, run `python -m tools.fork_video ROOT low` in a working copy containing the logs, trajectories and corresponding `paired/low/frames/*.jpg`. The camera encoder declines to replace existing output. Use the following commands to capture new footage. Repeating the simulation can give different outcomes.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v68-studio-new'
$model = 'reference/fork/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u fork_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.fork_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
