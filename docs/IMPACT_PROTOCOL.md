# V13 · Frozen multi-object prediction protocol

The contact checkpoint, the trajectory mixer and this scoring procedure are fixed before collecting evaluation trajectories. Development uses only train and validation. This is a new state-based benchmark in Isaac Sim. Scores cannot be compared directly with the V6 RGB-D or V12 panel tasks.

## Capture

Use [impact_generate.py](../impact_generate.py) with batch size 48, Isaac Sim 6.2.0-rc.14 CPU PhysX, TGS 8/4, CCD enabled and 120 Hz. Each 0.90 m square contains four or six frictionless spheres in a plane with zero gravity, no rotation and linear damping 0.06/s. Each has mass 0.16–0.36 kg, radius 41–62 mm and one of three material IDs. The initial layout encourages a chain involving bodies 0, 1 and 2. Additional spheres start in random nonoverlapping positions.

| Split | Worlds | Bodies | Duration | Half-period of a push |
| --- | ---: | ---: | ---: | --- |
| Train | 1,920 | 4 | 10 s | 50, 100 or 200 ms per block |
| Validation | 96 | 4 | 10 s | 50, 100 or 200 ms per block |
| Test | 128 | 4 | 10 s | 200 ms |
| Rapid | 128 | 4 | 10 s | 25 ms |
| Crowded | 96 | 6 | 10 s | 200 ms |

[Sampler](../impact_lab/protocol.py) and [physics settings](../impact_lab/physx.py). For each 400 ms block a force vector acts on one sphere, alternating with a return stroke at −0.55 times that vector. Test and rapid reuse the same layouts, materials, bodies, forces and per-block vector impulse and absolute impulse. Only timing differs. These constitute 128 matched pairs plus 96 separate crowded worlds. Reversal rate can change collision frequency and motion amplitude. Rapid need not have higher aggregate error.

## Inputs, training and comparisons

All open-loop models receive the measured initial XY positions and velocities, mass, radius, material ID, arena and a complete force plan. Only feedback consumes later measurements. The edge network learns from isolated impacts and separating contacts. Its two outputs distinguish post-impact normal velocity from displacement during the current tick. Select the checkpoint with the lowest 120 Hz validation mean position error over ten seconds. The mixer uses training forecasts from that checkpoint. Select the mixer by 10 Hz validation mean position error. All evaluation is at 120 Hz.

- **Analytic** uses Newton restitution with the simulator's coefficients, semi-implicit drift and penetration repair. **Nominal** uses the same coefficients with a displacement rule informed by development trajectories.
- **Learned** is the single contact graph rollout. **Smoothed** substitutes each 100 ms block's mean force, preserving impulse while losing within-block timing. On test and crowded these commands should match the originals.
- **Median** uses a smoothed geometric median of nine predictions. **Ensemble** learns weights on the central path, mean, geometric median and arena centre at each time and body. Eight paths start from fixed small perturbations. These point estimates can overlap.
- **Projected** clamps points to the arena and separates overlapping pairs for up to 24 passes per frame. It cannot guarantee continuity or conserve momentum. The correction never changes the input to the next predicted time.
- **Feedback** restarts the single learned model after scoring each second, with independent Gaussian errors of 0.2 mm and 5 mm/s per component. Nine noisy state updates are used at seconds 1 through 9. These are simulated state observations.

## Scoring

[Executable scores](../impact_lab/score.py) average Euclidean XY distance over bodies and all 1,200 future ticks equally, in mm. Also record the last tick, the curve, the 95th percentile of world-average errors and the fraction of ticks with any pair overlapping by more than 5 mm. Report paired gains as the first method's error minus the second's. Use 5,000 paired world bootstrap draws with seed 13017 and the 2.5th and 97.5th percentiles. These intervals condition on a single training run.

[Event labels](../impact_lab/events.py) come from measured state and applied force for scoring only. A pair onset requires opposing residual normal impulses above 1 mN·s and pre-step separation within the contact margin plus 10 µm. A chain requires two different pairs sharing a body, with onsets 1–48 ticks apart. A reversal requires antiparallel commands on the same body on adjacent ticks. A joint event is a chain where any of its three bodies reversed within the last 30 ticks, inclusive of the completion tick. The detector can miss simultaneous or swept collisions.

For each onset at tick t, average errors at t+1 through t+120 on the ongoing forecast. Exclude incomplete windows, average over eligible onsets per world and then over eligible worlds. Windows can overlap. These conditional summaries include prior drift and later interactions. They do not isolate a causal effect per impact. For the player, sort by single-trajectory mean error and show zero-based ranks 0, floor(N/2), floor(0.9 N) and N−1 for every split at 30 Hz.
