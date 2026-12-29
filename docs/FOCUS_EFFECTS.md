# V132 · Which Franka commands changed after the V130 update?

[Policy training](FOCUS_POLICY.md) · [Independent results](FOCUS_RESULTS.md) · [Replay code](../focus_lab/learn_audit.py) · [Decision records](../reference/focus/effects.json)

The learned update changed **3 of 201** second and third push proposals on the 108 new layouts. Franka executed all three. The [audit](../focus_lab/learn_audit.py) recomputes the V124, V126 and V130 predictions on each of 692 physically feasible queues in the V132 arm. It keeps the candidates, physical checks, angular risk, sweep and tilt vetoes fixed. Removing the V130 increment restores the V126 fee. Restoring just the V126 actor while keeping the newer critic changed the same three proposals.

| Recorded decision | Previous queue → new queue | Change in commanded endpoint | V132 final error | V132 peak neighbor drift |
|---|---:|---:|---:|---:|
| [High 008, push 2](../reference/focus/paired/high/full-008.json) | 0 → 3 | 2.31 mm | 11.07 mm | 20.27 mm |
| [West 012, push 2](../reference/focus/paired/west/full-012.json) | 1 → 0 | 35.05 mm | 4.86 mm | <0.01 mm |
| [West 014, push 3](../reference/focus/paired/west/full-014.json) | 0 → 1 | 9.86 mm | 8.46 mm | 11.07 mm |

Queue indices start at zero. Endpoint change is the XY distance between the first commands in the two queues, before servo corrections. In West 012 the previous winner led by only 0.26 mm of cost, so a small price change switched the endpoint by 35 mm. The absolute price adjustment averaged 0.80 mm and reached its 2 mm cap on 54 queues. The only visual replacement among these 201 decisions happened separately on [Low 006, push 3](../reference/focus/paired/low/full-006.json).

The two West layouts passed and High 008 failed. These outcomes belong to the executed trajectories. The alternative ranked commands have no measured outcome here. See the [separate physical controls](FOCUS_RESULTS.md) for the `nolearn` ablation.

## Forecasts on the same issued actions

Twelve strokes exceeded 20 mm of neighbor displacement from the start of the episode. The audit measures the peak during each stroke at 240 Hz. Breach Brier score worsened from **0.05212 to 0.05257** and peak displacement MAE rose from **2.81 to 2.87 mm**. The V130 critic offered no aggregate gain on these actions.

Across 108 second decisions per controller, median planning time fell from 79.94 to 62.56 ms and P95 fell from **111.21 to 95.68 ms**. The comparison includes the entire V132 controller. It cannot isolate the contribution of any one optimization.

## Watch the first layout in each family

The [studio films](../tools/focus_video.py) show the shared probe and the V132 continuation with both goal-distance traces. Each camera keeps its own acquisition timestamp. The side panel counts recovered body observations over repeated exposures. During a stroke, the displayed offsets are requests along and to the left of the push direction. The controller smooths those requests before commanding the arm.

| Trial 000 | V132 final error | Peak drift | Result |
|---|---:|---:|---|
| [Low](../reference/focus/low-pair.mp4) | 19.43 mm | 13.47 mm | Outside goal |
| [High](../reference/focus/high-pair.mp4) | 27.87 mm | 22.22 mm | Outside goal and over drift limit |
| [West](../reference/focus/west-pair.mp4) | 2.38 mm | 12.20 mm | Joint success |
| [East](../reference/focus/east-pair.mp4) | 13.22 mm | 19.21 mm | Outside goal |

Run `python -B -m focus_lab.learn_audit` to check the published decisions. To rebuild a film, make a [fresh paired recording with `--studio`](FOCUS_CONTROL.md#rerun-in-isaac-sim), then run `python -B -m tools.focus_video runs/new132 west` with FFmpeg and libx264 available. Raw studio JPEGs stay local. Each exported film contains all recorded 15 Hz studio frames followed by a three-second summary.
