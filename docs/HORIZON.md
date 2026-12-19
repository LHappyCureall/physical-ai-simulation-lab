# V39–V40 · Planning several contacts with a displacement limit

[Execution replay and learning](HORIZON_LEARNING.md) · [84-second prediction](HORIZON_LONG.md) · [Planner](../horizon_lab/planner.py) · [Score archive](../reference/horizon/scores/) · [中文摘要](README.zh-CN.md)

**Franka passed 38 of 108 new layouts (35.2%, Wilson 95% interval 26.8–44.6%).** All 362 online searches finished within 200 ms on the test machine. On the 12 layouts shared with V38, V40 reduced neighbor violations from five to three and lost two joint successes. The strongest evidence of a regression is the larger distance left to the goal. We retain V38 as the reference controller.

![Outcomes of 108 RGB-D trials, the 12 paired layouts and measured planning times](../reference/horizon/franka.png)

## Two runs from the scored dataset

| Video | What happened | Final XY error | Peak neighbor motion | Joint result |
|---|---|---:|---:|---|
| [Make room](../reference/horizon/make-room.mp4) · [trace](../reference/horizon/holdout/low/full-000.json) | Franka probed, moved the red piece 9.16 mm, took a detour and corrected the target. | 4.02 mm | 19.29 mm | Pass |
| [Detour](../reference/horizon/detour.mp4) · [trace](../reference/horizon/paired/low/full-000.json) | Three detour decisions left 13.34 mm of transverse error after five strokes. | 13.82 mm | 15.71 mm | Miss |

The side camera recorded the first low-friction Full trial in each block during execution in Isaac Sim. The overlays combine the selected plan with synchronized simulator measurements. Later strokes in a queue are proposals. Only its first command runs before a new observation. The chart tracks the largest displacement reached since reset, including any excursion that later recovers.

## Task and independent tests

A joint-driven simulated Panda uses a paddle to move one of three objects. Each trial allows **five strokes including the shared probe**. After each stroke the controller receives RGB-D poses and the aggregate hand impulse. The benchmark records simulator states separately for supervision, scoring and the video overlays. A successful trial must meet both conditions.

* The final center of the target is within 10 mm of its XY goal.
* At **every 240 Hz physics tick**, each neighbor's XY center stays within 20 mm of its own settled reset center, including the probe and any deliberate move.

We count every stop and exhausted budget. This tests displacement from reset, so cumulative path length and rotational sweep are separate quantities. Rotation enters the planner's geometry and costs. There is no final yaw requirement.

The [protocol](../horizon_lab/robot.py) varies layouts, goals and physical properties within familiar geometry families. All new layouts are separate from the V39 replay. Low and high denote target friction groups.

| Study | Seeds | New layouts | Controllers per layout | Executions | Full passes |
|---|---|---:|---:|---:|---:|
| [Paired ablations](../reference/horizon/scores/paired.json) | 40062 / 40063 | 6 + 6 | 4 | 48 | 4/12 |
| [Independent extension](../reference/horizon/scores/holdout.json) | 40072 / 40073 | 48 + 48 | 1 | 96 | 34/96 |
| [Primary total](../reference/horizon/scores/summary.json) | Both blocks | 108 | | 144 | 38/108 |
| [Separate follow-up](../reference/horizon/scores/reserve.json) | 40102 / 40103 | 6 + 6 | 2 | 24 | 8/12 |

The 96-layout extension yielded 20/48 successes at low friction and 14/48 at high friction. Comparisons against V38 use only the matched 12 layouts. The follow-up was designed after inspecting failures and is excluded from the primary total.

## What changed

**V39 learns from attempts that failed as well as those that worked.** The [experience archive](../reference/horizon/learning/replay.json) links 42 successes and 126 failures from V36 and V38 to 376 executed post-probe actions. We kept all policies on each layout together across 48 training, 12 validation and 12 test layouts. The frozen dynamical model generated 10,126 additional training transitions. Offline Double Q updates combine executed and simulated experience. Only measured actions supervise next-stroke peak risk and inter-object contact. The [training report](HORIZON_LEARNING.md) describes the reward, event features, two 4,800-update fits and validation selection.

**V40 searches one to four strokes ahead.** The [controller](../horizon_lab/planner.py) updates the target's material estimate from its contact history. It excludes deliberate obstacle pushes from this update. It can push directly, use eccentric contact, change approach, move the nearest obstacle once and reuse a predicted continuation. The maximum depth increases at target errors of 24, 48 and 80 mm, subject to the remaining budget. A sufficiently robust predicted hit can end the search early.

* The beam uses the predicted orientation and translation of all three bodies. Separating-axis tests check two terminal offsets inside the goal tolerance. The score penalizes unnecessary rotation, neighbor travel and a poor fit near the goal.
* At depths one through four, up to four, three, two and one finalists respectively undergo a second check across five material hypotheses. The [native solver](../fidelity_lab/contact.cpp) records the maximum neighbor displacement at 60 Hz throughout each predicted stroke. The planner also checks the [recurrent model](../reach_lab/residual.py)'s corrected endpoints. It rejects sequences above 20 mm in any reviewed hypothesis and stops if none survives.
* The score adds −6 mm times action value and +7 mm times predicted next-stroke breach probability. The controller executes the first stroke of the lowest-cost feasible sequence, observes the result and replans. The forecast constraint cannot guarantee the same bound at execution.

## Where the controller loses

Of 108 trials, 42 reached the goal and 22 exceeded the displacement limit. **48 missed only the goal, four failed only on displacement and 18 failed both tests.** Absolute transverse error alone exceeded 10 mm on 49 layouts. Mean final miss was 22.60 mm and mean peak displacement was 17.27 mm. An endpoint-only check gave the same pass count on this cohort. The previous [V38 study](SEQUENCE.md#five-push-extension-and-timing) includes a transient violation that an endpoint check missed.

| Paired controller | Joint | Goal reached | Breaches | Mean miss mm | Mean peak mm | Search p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|
| V38 Sequence | 6/12 | 10 | 5 | 10.79 | 20.78 | 114.01 / 132.12 |
| Short | 3/12 | 3 | 2 | 40.42 | 14.61 | 89.68 / 97.63 |
| Physics | 4/12 | 5 | 2 | 28.19 | 18.60 | 106.31 / 114.84 |
| V40 Full | 4/12 | 5 | 3 | 30.30 | 17.40 | 108.68 / 142.19 |

Short caps the horizon at one and thus also removes multi-step proposals. Physics drops the learned Q and risk terms while retaining the recurrent correction to the physical forecast. Full and Physics passed exactly the same four layouts. Compared with V38, Full gained zero and lost two, with four shared successes and six shared failures (two-sided exact McNemar p = 0.50). Mean miss increased 19.51 mm (paired bootstrap 95% interval 5.36–37.28). Mean peak fell 3.39 mm (−1.34 to 8.69). The small paired sample gives limited precision.

**Follow-up on 12 further layouts.** We tried reserving more of the displacement allowance early, penalizing stalled approaches and bringing forward fine corrections within 45 mm. The 20 mm check stayed fixed. Original Full passed 8/12 with one violation and the variant passed 6/12 with two. The variant gained zero and lost two (p = 0.50). Mean final error rose from 12.24 to 16.45 mm. We did not adopt the change. A useful next experiment would pair a lateral correction policy with V38 and V40 on a larger fresh block, tracking how often a safe approach can still reach the goal.

## Forecasts, decisions and compute

Across Full's 468 strokes, the 360 commands after the probe included 246 direct approaches, 81 detours and 33 deliberate neighbor pushes. All 33 contacted the intended neighbor, with a mean displacement of 12.92 mm and mean turn of 7.93°. Nine of those trials passed. The controller chose which layouts needed a move, so this subset alone cannot establish its benefit.

| Depth in strokes | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Deepest explored in 362 searches | 104 | 130 | 88 | 40 |
| Selected in 360 executed plans | 203 | 109 | 40 | 8 |

Of 2,129 reviewed sequences, 1,773 passed the model constraint. Two searches returned no verified plan. For executed post-probe strokes the nominal peak prediction had 1.91 mm mean absolute error. Mean one-stroke target errors were 3.62 mm in XY and 4.78° in orientation. Neighbors averaged 1.50 mm and 1.64°.

On the 63 held-out V39 actions the event critic reduced breach Brier loss from 0.12163 to 0.09864, while terminal utility error increased from 0.23211 to 0.23538. The [transfer audit](../reference/horizon/scores/transfer.json) scored both frozen critics on the same 360 actions chosen by V40 Full. The reduction was only 0.00054 (95% interval −0.00323 to 0.00430). Average event-model risk was 11.98% against 22/360 observed breaches (6.11%). This comparison holds the action fixed. A different critic could select different actions.

The Full search median, p95 and maximum were **70.25, 109.68 and 155.01 ms**. The timer covers material inference, proposal generation, physical solves, critic evaluation and decision logging. It excludes startup, sensing and arm motion. The host ran Isaac Sim 6.2.0-rc.14 with RTX 4090 rendering and six CPU solver workers. These are measured times on this host. The planner has no guaranteed hard deadline.

Across all 144 primary executions, all 2,286 expected body poses were recovered and all 673 planner calls, including probes and stops, stayed within 200 ms. Four of 5,059,560 prediction ticks failed the convergence check and remain in the results. We replayed all 673 decisions from the sensor records and another 112 in the follow-up.

## Does the long-horizon model rotate more accurately?

A [separate free-body experiment](HORIZON_LONG.md) trained local and collision-graph SO(3) residuals across three seeds for 17,280 updates in total. On eight fresh 84-second, eight-body worlds, the graph averaged **101.38°** orientation error, versus 101.97° for the local model and 100.95° for V38. The graph's mean error during the first second after the second impact fell from 81.08° for Local to 79.04°, but V38 reached 77.05°.

In the separate 24-second RGB-D replay with 5 Hz feedback, the graph averaged 7.993° against 1.481° for V38. Limiting the correction after inspecting these results reduced the graph error to 1.486° with 99.91% of updates clipped. This exploratory change needs an independent test. The Franka experiments retain the previous physical predictor and recurrent correction.

## Verify and reproduce

From the repository root, use Python 3.12, the [world dependencies](../requirements-world.txt), PyTorch 2.11.0, a C++17 g++ compiler and the earlier reference archives. The following commands check the saved captures and regenerate plans from RGB-D, previous commands and hand impulses. Timing comes from the original runs.

```powershell
python -m unittest discover -s tests
python -m horizon_lab.replay reference/horizon
python -m horizon_lab.critic_transfer reference/horizon
python -m horizon_lab.reserve reference/horizon
python -m horizon_lab.replay reference/horizon --block reserve
python -m horizon_lab.figure reference/horizon
```

See the [critic](HORIZON_LEARNING.md#reproduce) and [long-horizon](HORIZON_LONG.md#reproduce) instructions to retrain. For new robot trials, configure the local Panda assets as in [V36](REACH.md) and set ISAAC_SIM_ROOT. Use a fresh destination. FFmpeg with libx264 encodes the studio frames. Git tracks the videos and synchronized measurements. Capture regenerates the intermediate JPEGs.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = "$PWD/runs/horizon-new"
New-Item -ItemType Directory -Path $dest -ErrorAction Stop
Copy-Item -Recurse -LiteralPath "$PWD/reference/horizon/learning" -Destination "$dest/learning"
foreach ($block in 'paired','holdout','reserve') {
    foreach ($split in 'low','high') {
        $extra = @()
        if ($block -ne 'paired') { $extra += "--$block" }
        if ($split -eq 'low' -and $block -ne 'reserve') { $extra += '--studio' }
        & $kit -B -u "$PWD/horizon_franka.py" --out "$dest/$block/$split" --model "$dest/learning/weights.npz" --split $split --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed in $block/$split" }
    }
}
python -m horizon_lab.score $dest --publish
python -m horizon_lab.critic_transfer $dest --publish
python -m horizon_lab.reserve $dest --publish
python -m horizon_lab.replay $dest
python -m horizon_lab.replay $dest --block reserve
python -m horizon_lab.figure $dest
python -m tools.horizon_video $dest "$dest/holdout/low" holdout
python -m tools.horizon_video $dest "$dest/paired/low" paired
```
