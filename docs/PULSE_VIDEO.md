# V172 · What happens after Franka brakes?

[Watch the films](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film) · [Trial protocol](PULSE_CONTROL.md) · [Film index and hashes](../reference/pulse/film-index.json) · [All paired results](../reference/pulse/scores/paired.json)

On **East 010**, Franka began braking with a neighbor just 10.72 mm from its starting position. The controller predicted that the neighbor would cross the 20 mm limit. Watch the next 16 physics ticks to see how far it kept moving.

[![East 010 at tick 965. The first brake latch coincides with a forecast of 20.22 mm and measured drift of 10.72 mm.](../reference/pulse/film-brake.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film)

## Four paired trials

The left panel shows V148 and the right shows V172. Both start from the same recorded probe, counted as push one. Select **Inspect this push** below a movie to open its layout and highlighted tick. The last two columns give **final target error / peak neighbor displacement** in millimeters. Passing requires a final error of at most 10 mm and displacement of at most 20 mm for each neighbor throughout the trial, including lift and withdrawal.

| Watch online | MP4 | Push · global tick | V148 | V172 |
|---|---|---:|---:|---:|
| [East 010 · Active braking](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film) | [11.4 s](../reference/pulse/film-brake.mp4) | 2 · 965 | 14.89 / 16.70 | **8.78 / 15.74** |
| [Low 004 · Second-push timing](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=clock#film) | [14.0 s](../reference/pulse/film-clock.mp4) | 2 · 933 | **2.37 / 9.57** | **1.40 / 8.74** |
| [Low 020 · Gained pass](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=gain#film) | [19.2 s](../reference/pulse/film-gain.mp4) | 5 · 2865 | 10.81 / 16.33 | **9.64 / 17.02** |
| [Low 003 · Lost pass](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=loss#film) | [19.1 s](../reference/pulse/film-loss.mp4) | 2 · 1021 | **9.97 / 18.64** | 38.87 / 8.74 |

**East 010.** Both controllers issued the same nominal second push. At local tick +72, the [V172 visual estimate](../reference/pulse/paired/east/full-010.json) placed the first neighbor 10.86 mm from reset and moving outward at 0.668 mm per tick. Extrapolating 14 ticks gave 20.22 mm. The brake reduced the forward speed cap to zero over four ticks (16.7 ms). The neighbor reached its measured peak of 15.74 mm at tick 981.

The film shows a **0.00 mm setpoint cut at the latch**. The first reduction came one tick later. By tick 1003, the largest reduction in commanded forward position had reached 29.96 mm. That value measures the change to the command at a single tick. Both controllers kept the neighbors within bounds. Only V172 reached the goal tolerance. To isolate the brake's contribution, see the [separate physical replays with identical feedback requests](PULSE_STOP.md#isolating-the-mechanical-effect).

**Low 004.** The [second push](../reference/pulse/paired/low/full-004.json) began at global tick 893. The first hand impulse affected the pose at +40, exactly when V172 took its first feedback image. The midpoint rule would have waited until +48, **33.3 ms later**. V172 moved two images from +116 and +124 to +40 and +44, retaining 13 regular and 10 extra frames. The two timeline rows compare schedules for the same V172 command. The [fixed-budget experiment](PULSE_CLOCK.md#physical-comparison-at-fixed-frame-count) separately executes both schedules in Isaac Sim.

**Low 020.** After four pushes, V172 was 12.67 mm from the goal and V148 was 17.00 mm away. Both used the final push. V172 finished 0.36 mm inside the tolerance and V148 finished 0.81 mm outside it.

**Low 003.** Both controllers were about 39 mm from the goal after push two. The [V172 planner](../reference/pulse/paired/low/full-003.json) could not verify another trajectory within the drift limit and stopped. Its final pose stays on screen as [V148](../reference/pulse/paired/low/v148-003.json) uses the remaining three pushes and finishes just 0.03 mm inside the tolerance.

The [film selector](../tools/pulse_video.py) prioritizes the largest command reduction following a trial's first latch, then the earliest moved second-push image. The remaining comparisons illustrate opposite pass outcomes. Across [all 108 layouts](../reference/pulse/scores/summary.json), V172 passed 59, V148 passed 60 and V168 passed 59. Relative to V148, V172 gained two passes and lost three. The films include both gains.

## Four scenes in the studio

[![Isaac Sim studio views of Franka on the first layout in Low, High, West and East.](../reference/pulse/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=studio#film)

The [four-scene film](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=studio#film) shows V172 on layout 000 in each scene at 15 fps ([MP4, 16.1 s](../reference/pulse/film-studio.mp4)). All four stayed within the drift limit. East passed with 6.75 mm of final error. Low, High and West finished 18.70, 10.83 and 47.55 mm from the goal, respectively.

The paired films run at 30 fps, slow to quarter speed around the highlighted event and pause there for 1.5 seconds. Simulation time advances at 240 ticks per second. Each upper panel pairs the latest camera image with a top view reconstructed from measured 3D poses. Black backgrounds isolate object pixels. Peak turn measures the largest rotation of any of the three bodies since the start of the current push.

## Verify the films

From the repository root, use the [analysis environment](../CONTRIBUTING.md) and FFmpeg.

```powershell
python -B -m tools.pulse_video reference/pulse --select
python -B -m tools.pulse_video reference/pulse --verify
```

Verification reconstructs the exposure schedules and capped setpoints, checks the selected sources, timelines and website copies, and decodes all 2,154 frames. For [fresh trials](PULSE_CONTROL.md#collect-new-runs), retain the studio JPEGs and place the matching frozen `clock/clock.npz` under the run root. Encode into a new directory with `python -B -m tools.pulse_video runs/new172 --out runs/new172-films`.
