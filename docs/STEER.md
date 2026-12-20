# V43–V44 · Which approach leaves room for the last push?

[Learned continuation scores](STEER_LEARNING.md) · [Camera scheduling study](STEER_LONG.md) · [Paired records](../reference/steer/scores/pilot.json) · [V42 main experiment](REFINE.md)

V42 often predicted that the last push would miss. We tested whether looking at the shape, orientation and free space **after the first proposed contact** could help Franka choose an earlier approach. This follow-up uses 12 additional layouts. None of its 48 runs enter the earlier 104-layout comparison.

## From experience to control

[V43](../steer_lab/viability_fit.py) used 1,305 intermediate states from 376 previous executions. It keeps all attempts on a layout together across 160 training, 32 validation and 32 historical test layouts. On the test partition, geometric features reduced Brier loss from 0.2182 to 0.1294 compared with distance, drift and remaining budget alone. The model estimates the chance that the historical controllers will finish from this pose. It cannot establish physical impossibility.

The [V44 controller](../steer_lab/planner.py) changes how the V42 candidate search ranks and expands contacts.

1. Give the planner a two-contact lookahead until the goal is within 23 mm or only one stroke remains. Prioritize reducing undershoot along the reset-to-goal line. Keep at most six distinct first contacts for branching.
2. Apply the uniform replay model, which had lower XY error on V42's frozen transfer audit. When another push remains, subtract up to 29.24 mm from the cost based on the estimated probability of completion after contact. This uses the nominal forecast during screening and the weighted material forecasts during verification. Keep the five-hypothesis, whole-queue 20 mm predicted displacement check.
3. Execute just the first push, with fresh RGB-D observations after settling. During target pushes [the camera policy](../steer_lab/servo.py) keeps the 15 Hz schedule for fine positioning, predicted neighbor motion of at least 13 mm or predicted spread of at least 3 mm. Other target approaches take every second in-stroke observation. All rates refer to simulated time.

## Independent Franka pilot

We used seeds 44072 and 44073, six resets per friction group. The [V42 scoring rules](REFINE_PROTOCOL.md) stay fixed. Every controller used up to five pushes, including the probe. Passing requires a final XY error at most 10 mm and no neighbor farther than 20 mm from its start at any 240 Hz tick. Each row uses exactly the same 12 scheduled layouts. These are familiar shape families.

| Policy | Joint | Breaches | Mean miss mm | Mean absolute lateral mm | In-push frames | Search p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| V42 | 4/12 | 0 | 20.97 | 9.19 | 129 | 237.28 |
| V44 without learned continuation scores | 4/12 | 2 | 27.08 | 8.01 | 112 | 223.54 |
| V44 at fixed 15 Hz | 6/12 | 0 | 26.34 | 6.28 | 118 | 211.81 |
| V44 Full | 4/12 | 2 | 20.60 | 5.62 | 110 | 183.47 |

Full traded one gain for one loss against V42. Fixed passed two more layouts than Full, with a two-sided exact McNemar p-value of 0.50. Only two of Full's 34 sampled pushes used the lower rate. Different executed trajectories, occlusions and push counts affect the number of frames. This small test gives no reliable evidence that reducing the camera rate helps. The 150 ms target was missed by every method in the pilot, including the rerun of V42. Timing reflects concurrent captures and other work on the host. Camera acquisition, visual servo and robot motion are timed separately from planning.

The [audit](../steer_lab/audit.py) checked the layout identities, scan, physical readbacks and model hashes, then regenerated 225 decisions and 469 in-push visual updates. One unconverged V42 prediction tick remains in the results. The separate [camera allocation experiment](STEER_LONG.md) tests 1 Hz and 5 Hz updates for free bodies in archived RGB-D worlds.

## Reproduce

Use the V42 environment and reference archives. Run the following from the repository root.

```powershell
python -m unittest discover -s tests -p 'test_steer*.py'
python -m steer_lab.viability_fit reference/steer/learning
python -m steer_lab.audit reference/steer
```

To collect a fresh pilot with the published weights, configure the local Panda assets and use a new destination.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = "$PWD/runs/steer-new"
foreach ($split in 'low','high') {
    & $kit -B -u "$PWD/steer_franka.py" --out "$dest/pilot/$split" --model "$PWD/reference/steer/learning/weights.npz" --split $split --renders 6
    if ($LASTEXITCODE) { throw "Capture failed in $split" }
}
python -m steer_lab.audit $dest --publish
```
