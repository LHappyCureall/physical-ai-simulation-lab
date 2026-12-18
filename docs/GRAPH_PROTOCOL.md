# V14 · Coupled contacts and optical feedback

This protocol fixes the learned weights and evaluation code before generating the three held-out PhysX sets. The earlier V13 diagnostic set and one recorded Franka stroke are development examples. They are reported separately.

## Contact dynamics

[Sampling](../graph_lab/protocol.py) uses the [V13 physics engine](../impact_lab/physx.py) with its 0.90 m arena, three material categories, translational spheres and no friction. CPU PhysX runs at 120 Hz with CCD and TGS. Each trajectory lasts 12 seconds. Four-body scenes include a sphere hitting a fork, a squeeze and three neighbours converging on a hub. Six-body scenes add a fourth inward neighbour and a separate moving body. The designed approaches can miss or occur on adjacent ticks.

| Set | Worlds | Bodies | Force sign interval after the first 400 ms |
| --- | ---: | ---: | --- |
| Train | 3,072 | 4 | 50, 100 or 200 ms |
| Validation | 144 | 4 | 50, 100 or 200 ms |
| Test | 128 | 4 | 200 ms |
| Rapid | 128 | 4 | 25 ms |
| Star | 96 | 6 | 200 ms |

Test and rapid share initial conditions, a 400 ms unforced launch and the force budget in every subsequent 400 ms block. Initial sphere states, IDs, radii, masses, the arena and all 1,440 force commands are known to the predictor. No future state enters an open-loop forecast.

1. **Independent** sums [V13 learned edge responses](../impact_lab/rollout.py) in one pass.
2. **Joint** retains the same integrator and edge model. When a body has multiple neighbours or wall constraints, a [coupled solver](../graph_lab/solver.py) performs 48 simultaneous projected iterations on the mass-weighted contact matrix. It solves nonnegative impulses for velocity and displacement separately.
3. **GNN** adds two rounds of messages between contacts using signed and absolute couplings. Residuals correct both impulse channels. Training minimizes robust body-space errors on shared-contact steps. Select the checkpoint with the lowest 12-second validation path error at 120 Hz.
4. **Repaired** combines nine GNN trajectories using a second network trained on 120 times over the full 12 seconds. It includes a final-position loss term and is selected by mean 10 Hz validation distance. Apply V13 wall clipping and pair separation independently at each time. Compare with the frozen V13 nine-trajectory mixer using the same perturbations. Its final two seconds extrapolate beyond V13's ten-second training horizon.

## Scores

[Scoring code](../graph_lab/score.py) uses the mean Euclidean XY error across all bodies and all future ticks in millimetres. It records the final tick, time series, per-world errors and the rate of more than 5 mm of pair overlap. Paired world bootstrap intervals use 5,000 draws with seed 13017. They do not capture training-seed uncertainty.

A shared onset requires a measured pair impulse onset under the [V13 detector](../impact_lab/events.py) on a tick where a body is within the contact margin of two or more neighbours or walls. This is a geometric proxy. The two tests need not involve exactly the same bodies. For each world with such an event during the unforced launch, measure the next 120 predicted positions beginning with the resulting state. Do not restart at the event. Also compare one-step velocity errors at the 57 previously identified V13 ticks as a retrospective diagnostic. Select replay cases at the minimum, middle rank and maximum 12-second GNN error in each held-out set.

## RGB-D

Use the [calibrated observer](../graph_lab/camera.py) to segment by chroma and fit sphere centres to unprojected depth points with known height and radius. Estimate velocities using up to two preceding 30 Hz intervals. No future image or measured velocity enters an observation. Skip updates that lack a complete measurement. Score predictions before refresh.

- **Repeated observation test.** Re-render the recorded poses of the first eight test and first eight rapid worlds with an [RTX camera](../graph_lab/atlas.py). At seconds 1 through 11 use that image and the two preceding 30 Hz frames. Both open-loop and feedback start from the same measured initial state. Camera feedback changes the forecast only. The first eight layouts are shared across the two sets.
- **Franka demonstration.** Run the [joint-driven Panda](../graph_lab/franka.py) at 240 Hz with synchronized 30 Hz RTX images. Use three frames strictly after the last hand impulse. Begin at the third frame, before the sphere cluster collides, with positions and velocities estimated from RGB-D. Compare independent, joint and graph forecasts with zero subsequent actions. Test graph state refreshes every 30 or three frames. Use measured contact sensor impulses for event marks. The camera informs initial aiming and updates the world model after launch. The arm follows a prescribed stroke and does not replan.
