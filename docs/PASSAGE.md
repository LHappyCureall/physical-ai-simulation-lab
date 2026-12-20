# V45–V46 · Can Franka leave room for the last push?

[104 matched layouts](../reference/passage/scores/paired.json) · [12 ablation layouts](../reference/passage/scores/ablate.json) · [Offline viewer](../reference/passage/inspect.html) · [Protocol](PASSAGE_PROTOCOL.md) · [Code](../passage_lab)

Franka learned to avoid disturbing nearby objects more often. It also left the target farther from the goal. **V46 passed 47/104 (45.2%), five short of the 50% target.** V38 passed 48 of the same layouts. The controller met the search-time target with a **136.87 ms p95**.

![Physical outcomes, shortfalls, separate ablations and search latency](../reference/passage/franka.png)

## What changed in the controller?

1. [V45](PASSAGE_LEARNING.md) learns joint success and terminal undershoot from 568 measured Franka trajectories. Its score uses the first proposed action and predicted state. An extra ranking loss compares nearby states where controllers took different actions. The independent transfer test on 396 V38 actions improved undershoot prediction relative to a simple distance model. Removing the ranking loss gave better joint predictions. A forecast on a frozen action and a closed-loop outcome answer different questions.
2. [V46](../passage_lab/planner.py) combines the V45 cost with V43's estimate of future success, target progress and a preference for early sideways approaches that leave displacement in reserve. It can take a bypass, push the target directly or deliberately move a neighbor once. A short probe starts each trial. A search looks up to four strokes ahead, reviews promising sequences under five material hypotheses and executes only the first stroke. A new overhead image and hand impulse inform the next plan.
3. [Shared contact solves](../passage_lab/branch.py) keep the position and three orientation axes at each nominal branch point. Child proposals solve one additional stroke. The learned corrections affect ranking and proposal geometry. Their poses do not overwrite the native solver's state. The final five-lane check still starts at the current observation. The V39 collision risk is logged as a diagnostic. It has no independent weight in the objective.
4. [During-push feedback](../passage_lab/servo.py) checks the next contact's risk and target spread to schedule 7.5 or 15 Hz RGB-D observations in simulation time. Final corrections request 15 Hz. If a shifted neighbor is stationary and the target remains far from its goal, the controller avoids adding a brake solely because of earlier drift. New motion can still trigger braking. No within-push correction is used for the probe or deliberate obstacle moves.

## Matched physical test

Both methods ran on **52 low-friction and 52 high-friction resets** in Isaac Sim. The 104 layouts and the separate 12 for ablations share no scheduled centers and goals with the 284 historical layouts. The shapes are familiar. Every execution received five pushes including the probe. The target must finish within 10 mm in XY and each neighbor must stay within 20 mm of its own settled initial center at every 240 Hz physics tick.

| Measure | V38 | V46 |
|---|---:|---:|
| Joint successes, low friction | 24/52 | 27/52 |
| Joint successes, high friction | 24/52 | 20/52 |
| Joint success rate, Wilson 95% interval | 46.2% [36.9, 55.7] | 45.2% [36.0, 54.8] |
| Inside target disk regardless of drift | 62 | 50 |
| Any neighbor breach | 35 | 18 |
| More than 10 mm short along the goal line | 15 | 26 |
| Mean final target distance | 11.43 mm | 17.42 mm |
| Mean absolute transverse offset | 8.38 mm | 12.28 mm |
| Mean peak neighbor drift | 19.75 mm | 16.53 mm |
| Online searches | 409 | 325 |
| Search p95 | 171.83 ms | 136.87 ms |
| Searches at or above 150 ms | 44 | 8 |

Both passed 39 layouts and neither passed 48. V46 gained 8 and lost 9. The joint change was −0.96 percentage points (95% paired interval −8.65 to +6.73 points, exact McNemar p = 1.0). Breaches fell by 16.35 points [6.73, 25.96]. Undershoots increased by 10.58 points [0.96, 20.19]. The direction of the trade-off also appears in the low-friction group, where 10 fewer breaches came with 7 more undershoots.

**Where the first action led.** After the shared probe V46 took a detour in 57 layouts (32 passes), started directly in 33 (13 passes) and tried a neighbor move in 14 (2 passes). Across all stages 40 deliberate moves occurred, all made measured contact, and 8 of those trials passed. Their mean obstacle displacement was 13.20 mm. The planner chose the route in response to the scene, so these frequencies cannot isolate the effect of a route.

### Last-push diagnosis

Of the 57 failures, 39 missed only the goal, 3 exceeded only the neighbor bound and 15 failed both. Among the 39 goal-only misses, 34 used all five pushes. Five of those 34 selected a predicted hit that missed in execution. **In 29 cases there was no predicted hit among the displacement-feasible finalists.** None had a predicted hit in the reviewed set but chose a predicted miss instead.

We ran an [expanded offline search](../reference/passage/scores/terminal.json) on these 29 pre-stroke observations. We varied direction, contact offset and length over 1,045 combinations per layout. After geometry screening and deduplication, the solver checked 17,894 commands across five material hypotheses. Of these, 7,338 stayed within the predicted displacement bound in all lanes. The best central prediction improved in 24 layouts, but **zero of the 29 had a feasible central hit**. The closest was 10.28 mm. These are model forecasts on selected failures. No alternative was executed. The grid cannot prove physical unreachability.

A useful next experiment would branch at pushes three and four on training layouts. Test whether the next observation leaves a feasible final contact and enough room to brake. Compare that objective with the current continuation score on a new matched population, particularly at high friction. Replaying the existing test as training would remove its value as a holdout.

## Timing and vision

Among 325 V46 searches, 38 reached depth four and six selected a four-command queue. The rest selected 163 one-step, 124 two-step and 28 three-step queues, or stopped after search in four cases. Shared prefixes required **45,117 simulated strokes**. Recomputing the same nominal proposals from their roots would have used 12,011 additional strokes, a 21.0% reduction in work. This estimate sums `(level.h − 1) × level.proposed` over the logged search levels. It leaves the five-lane verification unchanged. There were three unconverged solver ticks in 2,707,020. All remained in the report.

Online p95 was 136.87 ms [127.50, 143.92] across post-probe searches. Eight searches reached 150 ms, two exceeded 200 ms and the maximum was 222.64 ms. Time includes candidate generation, CPU simulation, scoring and decision record construction. It excludes image acquisition, registration, arm motion and startup. The groups ran concurrently on one host with a fixed controller order. Background work and scheduling can affect these measurements.

Franka requested 148 frames on 74 lower-rate strokes and 686 frames on 207 higher-rate strokes. The target was registered in 556/834 frames. Corrections changed 196 strokes. Registration plus feedback had a 43.52 ms p95 excluding rendering, and nine 15 Hz updates exceeded their nominal period. Sampling rates refer to the simulation clock.

## Independent ablations

All four methods ran on each of 12 additional layouts. Each incurred one displacement breach. The method order was fixed. These 48 trials are excluded from the main numerator and denominator.

| Version | Passes | Undershoots | Mean final error | Within-push frames |
|---|---:|---:|---:|---:|
| Remove V45 cost, retain V43 reachability | 6 | 3 | 26.90 mm | 92 |
| Remove dedicated bypass, staging and neighbor moves | 5 | 6 | 40.21 mm | 59 |
| Request fixed 15 Hz | 6 | 4 | 17.82 mm | 110 |
| Full V46 | 6 | 4 | 23.85 mm | 86 |

The success sets for full V46, fixed sensing and removing the V45 cost were identical. Dedicated route proposals gained one layout over the direct variant, which still allowed angled pushes. Adaptive feedback used 24 fewer frames than fixed sensing but had larger mean error. The study gives no clear evidence of a success gain from the learned score or adaptive cadence.

## Rotation after collisions

On strokes with inter-object contacts in both the present and previous stroke, one-step target SO(3) error averaged **4.94° for V38 (184 strokes) and 3.72° for V46 (154)**. The estimated reduction was 1.22° [0.10, 2.41]. The policies visited different states. This comparison includes the effects of visual correction and a fresh estimate after each push.

The [long-horizon study](PASSAGE_LONG.md) separately trained recurrent rotation heads for 17,280 optimizer updates with three paired seeds. Eight new 84-second Isaac Sim worlds had no camera resets. Repeated-impact pose error fell from 93.27° for V42 to 91.57° for V46, with an interval including zero. Increment error over 100 ms fell from 5.74° to 3.93°, but holding still scored 3.23°. Angular drift remains substantial. These free-body heads are evaluated separately from Franka's online planner.

## Follow a pair

[Low friction · 000](../reference/passage/low-pair.mp4) shows a detour and a 2.92 mm finish with 14.99 mm peak drift. [High friction · 000](../reference/passage/high-pair.mp4) shows an obstacle move, a 31.15 mm miss and a 25.46 mm peak. These are the first scheduled layouts. Each clip uses the V46 studio view, latest RGB-D observation, measured top-down centers and matched V38 error trace. The yellow line in the inset shows planned target positions. The camera image can stay unchanged between exposures.

Download the [offline comparison](../reference/passage/inspect.html) and open it locally. Choose the layouts where only one controller passed and move the slider one push at a time. The trial archives retain calibrated RGB-D images and measurements. Uncompressed studio image sequences stay local.

## Reproduce

See the [scoring protocol](PASSAGE_PROTOCOL.md), [policy study](PASSAGE_LEARNING.md) and [rotation study](PASSAGE_LONG.md) for training and detailed checks. The [score audit](../reference/passage/scores/summary.json) checks [capture hashes](../reference/passage/scores/sources.json) and reconstructs the physical outcomes. We replayed 996 decisions and 834 visual updates for the paired block, plus 203 decisions and 347 updates for ablations. Replay checks the generated plans and offsets against the stored sensor data. Timing remains the original measurement.

```powershell
python -m unittest discover -s tests -p 'test_passage*.py'
python -m passage_lab.policy_transfer reference/passage
python -m passage_lab.replay reference/passage
python -m passage_lab.terminal reference/passage
python -m passage_lab.inspect_pairs reference/passage
python -m passage_lab.figure reference/passage
```

For a new physical capture, use a fresh directory and the local Isaac Sim Python launcher. The studio option saves the first full trial in each group. The example below runs the groups sequentially. Measured latency will depend on host load.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v46-replication'
$model = 'reference/passage/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u passage_franka.py --out "$root/paired/$split" --model $model --split $split --renders 6 --studio
    & $sim -B -u passage_franka.py --out "$root/ablate/$split" --model $model --split $split --renders 6 --ablate
    python -m tools.passage_video $root "$root/paired/$split" $split
}
python -m passage_lab.score $root --publish
python -m passage_lab.terminal $root --publish
python -m passage_lab.replay $root
```
