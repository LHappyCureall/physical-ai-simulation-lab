# V74 · Training the target's angular momentum from 3D contacts

[Scanned contact patches](../stage_lab/contact.py) · [Recursive correction](../stage_lab/world.py) · [Window builder](../stage_lab/windows.py) · [Optimizer](../stage_lab/fit.py) · [Training evidence](../reference/stage/world/fit.json)

A final orientation does not identify the spin during contact. For each push we read the measured world angular velocity at its maximum norm, rotate the target's recorded body inertia into the world frame and form **L = R I Rᵀ ω**. Those three components are training labels only. At inference the controller has a scanned tile footprint, an initial RGB-D pose, estimated friction and mass, previous hand impulse and proposed commands.

## From contact impulses to a forecast

The nominal six-degree-of-freedom verifier propagates all three bodies. Its hypotheses still decide whether a path is physically admissible. A second differentiable layer models the target's response to the paddle and table. For a seven-tile target it places seven possible paddle contacts and seven possible support contacts. A smooth assignment weights the leading tiles by longitudinal entry and overlap with the paddle. Padded tiles receive zero weight.

The layer rotates the scanned footprint by the previous corrected heading and computes the inertia tensor of equal cuboids with the parallel-axis theorem. The paddle face and floor act at different heights. Their point velocities share the same translating and rotating rigid body. Four relaxed block Jacobi iterations update the impulses in parallel.

1. Form the velocity mismatch at each point using the same center velocity and spin.
2. Project the normal component onto the nonnegative half-line. Limit both tangential components together to the Coulomb disk.
3. Add the linear impulses to the center velocity. Sum **r × J** over all contacts and apply the inverse inertia tensor to update the three components of spin.

Internally impulses and inertia are divided by mass. The model converts angular momentum back to physical units before adding a neural residual expressed in the stroke frame. Signed features change sign under a reflection of the lateral direction. The previous momentum estimate, accumulated displacement and heading correction influence the next command. A final orientation loss therefore differentiates through previous contact geometry, impulses and residuals. Inertia scaling, contact height, drive and friction are trainable bounded parameters.

**Scope.** This is a reduced spatial contact model for one target starting each stroke at rest. It assumes a level settled pose, updates target XY and heading, and leaves neighbor poses, height and the original drift vetoes intact. Three-dimensional angular velocity and momentum are modeled during contact. Only the underlying verifier models direct neighbor contacts. The fixed iteration count supplies piecewise derivatives of the unrolled update. We do not backpropagate through the native verifier, the physical simulator or discrete action selection.

## Historical fits

The V56, V60, V64, V68 and V72 full-policy recordings provide 1,521 overlapping post-probe command windows. Each starts with a single observation. Intermediate measured states supply labels only. Use whole layouts for the split, retaining the last eight of 54 or the last five of 27 layouts within each family for diagnostics. Of 1,243 fit windows and 278 historical holdout windows, 156 and 43 respectively reach four commands.

Three fits start from seed 74075 with the same 85 full-batch AdamW epochs and gradient clipping. The masked objective assigns equal total weight to each horizon. Robust position and quaternion losses are combined with a robust vector momentum loss. The two controls respectively remove the spatial solver and remove the momentum loss while retaining the recurrent network.

| Historical holdout | 1-step SO(3) | 2 | 3 | 4 | 4-step XY | 4-step peak-spin L error |
|---|---:|---:|---:|---:|---:|---:|
| Frozen guide | 5.41° | 8.02° | 11.70° | 14.42° | 11.11 mm | — |
| Joint fit | 5.52° | 7.99° | 11.42° | 14.33° | 9.98 mm | 0.343 |
| Without contact layer | 5.46° | 8.11° | 11.75° | 14.39° | 10.21 mm | 0.372 |
| Without momentum loss | 5.50° | 8.08° | 12.25° | 16.18° | 10.69 mm | 0.890 |

The last column is the mean Euclidean vector error in 10⁻³ kg m²/s at peak angular speed during push four. The 0.09° reduction from the guide to the coupled model is small. One-step error increased. These historical comparisons alone do not establish generalization to a new shape.

## Transfer to new target shapes

The [transient momentum audit](../stage_lab/momentum.py) reuses the saved joint model and refits both controls **only on the historical training split**. It checks the historical holdout values before evaluating the 108 new full-policy traces. All three models see the same V76 commands and the same initial sensor information. These are forecast comparisons on a common action sequence. Only the [component study](STAGE_RESULTS.md) executes a controller with the world correction switched off.

| Model on 45 complete four-step windows | Mean SO(3) error | Momentum vector error at peak angular speed (10⁻³ kg m²/s) |
|---|---:|---:|
| Frozen guide | 14.98° | — |
| Joint fit | 15.23° | 0.392 |
| Without contact layer | 14.96° | 0.404 |
| Without momentum loss | 15.34° | 0.950 |

Momentum supervision lowered the transient vector error. The settled orientation still lagged the frozen guide, and removing the contact layer also reduced the rotation error slightly. Learning spin at one instant does not determine how long it lasts. In these same windows the joint model brought mean XY error from 14.91 to 14.03 mm. A useful next test would compare the duration and direction of spin through subsequent impacts.

Run `python -m stage_lab.momentum` to recompute the [per-command vectors and four horizon summaries](../reference/stage/momentum.json). The script also compares the joint SO(3) means to the [independent rollout audit](../reference/stage/rollout.json).

## Verify the gradients

Run from the repository root in the analysis environment with PyTorch and the C++17 verifier.

```sh
python -m stage_lab.windows
python -m stage_lab.fit
python -m unittest discover -s tests -p test_stage_model.py
```

The commands rebuild the source windows, refit all three variants and compare the joint weights. The tests check spatial impulse balance, friction disks, a double-precision finite-difference gradient, zero influence of masked cells, forecast prefix agreement and a final loss gradient reaching the first action.
