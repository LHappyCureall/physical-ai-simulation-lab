# V133 · One checkpoint, three ways to push

[Compare the recordings](../reference/pivot/branch-pair.mp4) · [Physical audit](../reference/pivot/branches/audit.json) · [Experiment code](../pivot_lab/branches.py)

[![Three measured Franka branches from Low 016](../reference/pivot/branch-pair.png)](../reference/pivot/branch-pair.mp4)

In Low 016, moving the endpoint left by 4 mm changed the result after a further closed-loop decision. The sign is relative to the direction of the original target push.

| Third push | Final distance | Maximum neighbor drift | Joint pass |
|---|---:|---:|---|
| right | 17.31 mm | 17.48 mm | No |
| center | 16.54 mm | 18.06 mm | No |
| left | 8.12 mm | 14.41 mm | Yes |

The [video receipt](../reference/pivot/branch-pair.json) identifies the source files. The three cameras re-render measured arm joints and rigid body transforms in Isaac Sim without advancing the physics clock. The 30 fps playback slows a 240 Hz recording by a factor of four around the third contact. The target distance is measured at each tick and the running drift includes the historical first two pushes.

## Design and limits

The [V132 test set](FOCUS_RESULTS.md) now serves as development data. Six historical starts per family must have reached a third target push with one approach and no earlier breach. We select disagreements between V128 and V132 first, preferring V132 failures and then lower case numbers. This intentionally difficult sample cannot estimate an independent success rate.

For each start, restore the recorded state at the end of push two. The checkpoint includes body positions, orientations, linear and angular velocities and nine measured arm joints. The parked joint velocities are reset to zero and drive targets to the observed joint positions. Solver caches are fresh. The same saved overhead observation, executed command history and impulse history initialize the three continuations. Their order rotates by case to vary which intervention runs first.

The first command uses the archived target contact point, motion duration and servo prediction. A signed 4 mm endpoint offset probes the local lateral response. These diagnostic perturbations are applied **after** the old queue selection in simulation. They have the same descent check and the V132 feedback law. Any withdrawal or replacement at the third push makes the triple ineligible for learning. Subsequent motions use fresh RGB-D observations, V132 planning and the remaining action budget. The recorded center branch is a new physical execution and can differ from its source.

**24 of 24 triples** preserved all interventions. Across 24 starts the center passed 16, right passed 11 and left passed 10. An offset recovered one of the eight failed center runs. Choosing the best recorded action after observing the outcomes is an oracle comparison. The last start of each family is withheld from fitting.

## Reproduce

Run from the repository root after [setup](../CONTRIBUTING.md). The first two commands verify existing measurements. New captures require Windows Isaac Sim and an unused destination. Preserve the historical NPZ and JSON files.

```powershell
python -B -m pivot_lab.branches
python -B -m tools.pivot_fork_video reference/pivot/branches
$sim = 'C:/omninverse/python.bat'
foreach ($family in 'low','high','west','east') {
    & $sim -B -u pivot_branch.py --out "runs/new133/$family" --split $family --model reference/rescue/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Failed on $family" }
}
python -B -c "from pathlib import Path; from pivot_lab.branches import audit; audit(Path('runs/new133'),publish=True)"
```

For a fresh render of the published branch recording use `& $sim -B -u pivot_fork_render.py reference/pivot/branches --out runs/fork133`, then `python -B -m tools.pivot_fork_video reference/pivot/branches runs/fork133 --out runs/movie133`. A different physical experiment may produce different outcomes, so the film generator validates its caption against the actual scores.
