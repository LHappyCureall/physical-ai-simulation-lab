# V69–70 · Can a differentiable contact correction predict four real pushes?

[Training windows](../cycle_lab/windows.py) · [Model](../cycle_lab/world.py) · [Optimizer](../cycle_lab/fit.py) · [Weights and fit](../reference/cycle/world/) · [Checks](../tests/test_cycle_world.py)

A push that rotates a tile changes the lever arm of the next contact. We use the previous correction to update the next contact calculation, then differentiate the full sequence. The narrow question is how much this improves a strong 6-DoF forecast of a target at rest.

## What the model sees

The unit of time is one commanded push, including settling. From each full-policy run in V56, V60, V64 and V68, take every nonempty post-probe suffix. Read a single RGB-D pose estimate, the goal and reset, the current material posterior, the last integrated hand impulse, and one to four issued commands. Run the frozen nominal verifier and its legacy corrections once on the whole sequence. Its first lane provides the guide. No new observation is fed to the model after the first command. The recorded continuation can depend on subsequent measurements made by the original controller. This evaluates conditional dynamics on executed actions, not autonomous four-push action generation.

Windows from the same layout stay together. The first 46 of 54 or 22 of 27 layouts per family enter fitting. Remaining indices are a historical diagnostic, since earlier controllers have already been developed on this line of data. There are 988 fit windows and 224 diagnostic windows. Only 124 and 38 respectively reach four commands. Padding repeats the last item and contributes no loss. New V72 test layouts are excluded throughout development.

## What receives gradients

Use a normal along the paddle stroke and an in-plane tangent to its left. The lever in this basis is `r = (−32 mm, lateral offset)`. We form a two-dimensional contact operator from the inverse mass, scalar moment of inertia and a diagonal compliance term. Its off-diagonal element is `−r_x r_y / I`. In three unrolled Gauss–Seidel sweeps, clamp the normal impulse at zero from below and the tangent impulse to `±μ j_n`. Feed the resulting changes in velocity and spin to a small network with four memory channels. Drive, friction, inertia radius and compliance are trainable bounded scalings. They are effective parameters of the correction, without a claim that the true physical coefficients have been identified.

The network and the tangential and angular impulses update planar drift and heading. Drift changes the next lever and closing speed. The hidden state and accumulated heading return as inputs. A final-step loss can reach both the first command and the contact law. Derivatives are piecewise and follow the selected projection branches. The nominal multi-body solver, discrete candidate selection, live servo and Isaac Sim are outside this gradient path. A horizontal settled target is a modeling assumption. The model changes only its XY and orientation, preserving height, neighbors and all original drift vetoes. The independent evaluation includes a level-only control that keeps the guide heading.

The training loss combines robust XY distance and squared sine of half the quaternion geodesic angle inside separate smooth square roots. It averages valid windows at each horizon, giving all four horizons equal total weight. The three 125-epoch full-batch CPU fits use the same initialization seed, AdamW and gradient clipping. One ablation zeros both impulse contributions and their input features. Another clears drift, twist and memory after each prediction while keeping the upstream guide.

## Historical check before the independent test

| Model | 1 push SO(3) | 2 | 3 | 4 | 4-push XY |
|---|---:|---:|---:|---:|---:|
| Frozen guide | 5.55° | 8.06° | 11.90° | 14.60° | 11.35 mm |
| Joint correction | 5.76° | 8.11° | 11.86° | 14.96° | 10.55 mm |
| Refit without contact layer | 5.70° | 8.15° | 11.72° | 15.14° | 10.35 mm |
| Refit without recurrent state | 6.06° | 8.23° | 11.60° | 14.37° | 10.85 mm |

The coupled fit reduced four-push position error by 0.80 mm but increased mean orientation error by 0.36°. Neither the 10° objective nor a consistent benefit from recurrence follows from these results. The coupled model was frozen for the V72 test to evaluate what the full intervention actually does. The independent test uses normalized quaternion geodesics and the paired physical outcomes.

## Supplementary lever-arm experiment

The online model estimates its lever from the paddle centerline. In a separate [offline experiment](../cycle_lab/footprint.py) we rotated the scanned target tiles by the previous predicted heading, projected each tile onto and across the push direction, and downweighted tiles outside the swept paddle. A soft contact assignment estimates the lateral offset and depth of the leading face. The prior heading now changes the next contact estimate directly. Reflecting the signed inputs through the push axis reverses the neural angular correction.

Two matched 100-epoch fits share network size, seed and objective. One uses this tile assignment and the other uses just the paddle centerline. Both are auxiliary yaw predictors with the same nominal guide. Neither controlled the robot. On [38 historical four-push windows](../reference/cycle/world/footprint.json) the scanned variant averaged 16.43° versus 16.53° for the centerline, improving 19 cases. The frozen guide averaged 14.60°. The additional geometry alone did not solve the accumulated spin error. The [independent check](../reference/cycle/footprint_eval.json) uses exactly the same four-push cases as the primary test and verifies both published baseline means.

Run `python -m cycle_lab.footprint` to refit both variants and `python -m cycle_lab.footprint_eval` to reproduce the separate diagnostic after the rollout audit.

On all 37 independent four-step histories the centerline auxiliary fit averaged 11.41° and the scanned fit averaged 12.50°. Paired change was +1.09° with a 95% bootstrap interval of −0.99° to +3.31°. The scanned variant had the lower error on 19 histories. This does not show a clear gain. The primary online model remains the joint correction at 12.31°.

## Rebuild

From the repository root with the native verifier and PyTorch available, run the following commands. They reconstruct the windows, refit all three models, compare parameters and metrics, and exercise finite differences, temporal causality and the CUDA/CPU comparison when CUDA is present.

```sh
python -m cycle_lab.windows
python -m cycle_lab.fit
python -m unittest discover -s tests -p test_cycle_world.py
```

The two experiment commands accept `--publish` in an empty output location and refuse to overwrite their evidence. For hardware-independent inspection, start with [fit.json](../reference/cycle/world/fit.json).
