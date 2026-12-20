# V49 · Which pushes teach a better model?

[Main experiment](SELF_LEARNING.md) · [Collection control](../discovery_passive.py) · [Audit](../discovery_lab/ablation.py) · [Paired results](../reference/discovery/passive/comparison.json) · [Roadmap](ROADMAP.md)

**Keep the original V46 predictor for control.** A model trained on actively selected pushes did better on average than one trained on ordinary V46 pushes. Neither learned model consistently beat the original predictor. The active agent also disturbed more neighbors during collection.

## What was held fixed?

We ran a second Isaac Sim collection on the same 16 exploration layouts. V46 chose its ordinary minimum-cost feasible action at every step. A separate learner used the same observation pipeline, starting weights, features, clipping and update equation as the active agent. It could learn after a target push but could never change a command. Both runs had the same five-push ceiling, including the probe. Early stops and missed contacts remained in the record.

The [active sessions](../reference/discovery/) and [passive sessions](../reference/discovery/passive/) use matching scheduled poses, goals and physical parameters. The trajectories can diverge after the first changed decision. A surface session shares memory across its eight layouts. The measured cost of exploration is descriptive for these specific sequences.

| Exploration policy | Layouts | All pushes | Target commands | Target touches | RGB-D updates | Joint passes | Layouts over 20 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active | 16 | 63 | 40 | 39 | 40 | 4 | 4 |
| Ordinary V46 | 16 | 65 | 43 | 43 | 43 | 6 | 2 |

A touch requires the hand's summed normal impulse on the target to exceed 10⁻⁷ N·s during the stroke. On [low 002](../reference/discovery/low/explore-002.json), the fifth command targeted the object but missed. The camera still saw the response. Keeping that label gives the model an opportunity to learn about missed contact. Target touches and collisions between two objects are separate counts.

## Compare the frozen predictors

All three predictors see the same pre-action RGB-D estimates and V46 command. The active forecast was logged before execution. The passive comparison was added afterward. We replay its frozen model on those inputs with no updates. The evaluator uses the simulator's pose after each action. **The 12 held-out layouts are shared**, with 35 target actions and 35 actual target touches. No new test actions were executed for this ablation. In total the study comprises 44 episodes on 28 distinct layouts and 178 physical pushes in simulation.

| Predictive model | Training updates | Mean XY error | Mean SO(3) error |
|---|---:|---:|---:|
| V46 without the new correction | 0 | 3.936 mm | 6.258° |
| Ordinary V46 data | 43 | 3.980 mm | 6.878° |
| Active data | 40 | 3.807 mm | 6.357° |

Relative to learning from ordinary pushes, active selection reduced mean XY error by **0.173 mm** (95% interval −0.143 to +0.509) and rotation error by **0.521°** (−0.005 to +1.085). The mean position improvement came from only five of 12 layouts. Rotation improved in nine. Each interval includes zero.

**Equal-label sensitivity check.** Fit both models with the first 21 valid low-friction labels and the first 19 high-friction labels in time order. This omits three passive updates. The active advantage becomes 0.207 mm (−0.124 to +0.554) and 0.604° (+0.043 to +1.197). This is an exploratory comparison with multiple outcomes. Changing the data budget also changes which late observations survive. It does not establish that the active model outperforms V46.

Intervals use 5,000 paired resamples of whole layouts within each surface, seed 49087. They condition on one training run per method and surface. They do not describe uncertainty across repeated learning runs. In particular, a better average forecast than a weak learned comparator is insufficient evidence to change the controller.

## Reproduce

From a full checkout, use the [analysis dependencies](../requirements-world.txt) and C++17 compiler. This check replays both collections and verifies the main test, trained weights, hashes and paired differences. It reads the published files without replacing them.

```sh
python -m discovery_lab.ablation reference/discovery
```

For fresh data, first run the [active procedure](SELF_LEARNING.md#reproduction). Then use the same new root and checkpoint. Replace the local simulator path for your installation.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/discovery-new'
$model = 'reference/passage/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u discovery_passive.py --out "$root/passive/$split" --model $model --split $split --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Control collection failed for $split" }
}
python -m discovery_lab.ablation $root --publish
python -m discovery_lab.ablation $root
```

The results in this report come from recorded Isaac Sim sessions. Even with the same resets, later contacts and hardware timings can vary across fresh runs.
