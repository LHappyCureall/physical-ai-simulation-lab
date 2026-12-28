# V108 · When did Franka need a recovery move?

[Explore the trials](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#trials) · [Films](ANCHOR_VIDEO.md) · [Controller](ANCHOR_CONTROL.md) · [Scores](../reference/anchor/scores/summary.json) · [Recount the trials](#recount-the-trials)

**All 467 V108 planning decisions finished in under 100 ms.** P95 fell from 87.72 ms with V46 to 66.52 ms with V108. The new controller passed 69 of 108 matched layouts (63.89%). V46 passed 74 (68.52%) with fewer drift breaches, so V46 remains the default. Exceeding 70% required 76 passes.

The largest measurable regression was along the direction of the goal. **Eight searches stopped because every reviewed action failed the safety checks.** All eight runs kept the neighbors within their limits but stopped more than 10 mm short. Together they account for 77% of the increase in total absolute longitudinal error. A useful next test is to try a shorter contact or a different approach after an empty search while keeping the 20 mm drift limit.

## Joint outcomes on 108 paired layouts

A pass requires a final target distance of at most 10 mm and peak drift of at most 20 mm for each neighbor. Both controllers passed 63 layouts and both failed 28. V108 gained six passes and lost 11. The paired difference was −4.63 percentage points [−12.04, +2.78]. With two-sided exact McNemar *p* = 0.332, the data leave the direction of a change in success rate uncertain.

| Measured outcome | V46 | V108 |
|---|---:|---:|
| Joint passes with Wilson interval | 68.52% [59.25, 76.51] | 63.89% [54.50, 72.33] |
| Target finished within 10 mm | 76 | 70 |
| Within 10 mm but breached drift limit | 2 | 1 |
| Either neighbor exceeded 20 mm at any tick | 9 | 12 |
| Stopped early within drift limit and missed | 4 | 8 |
| Used all five pushes within drift limit and missed | 21 | 19 |
| Mean final target distance | 10.72 mm | 14.29 mm |
| Mean absolute longitudinal error | 5.42 mm | 9.56 mm |
| Mean absolute lateral error | 8.31 mm | 8.16 mm |
| Mean peak neighbor drift | 15.45 mm | 15.04 mm |

![Matched outcomes by scene, ablations and measured planning times](../reference/anchor/franka.png)

### Where did the extra error come from?

V108 increased mean absolute longitudinal error by **4.14 mm [1.51, 7.30]**. The corresponding change in lateral error was −0.16 mm [−1.43, +1.09]. The target stopped over 10 mm short along the reset-to-goal axis on 20 layouts, up from 10 with V46. Restricting the count to runs that stayed within the neighbor limit gives 11 and four respectively.

Of the eight rejected V108 searches, three occurred immediately after the probe. [High 001](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=high-1&push=1#trials), [West 022](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=west-22&push=1#trials) and [East 019](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=east-19&push=1#trials) stopped 101.95, 94.23 and 87.92 mm short. V46 missed all three as well.

The eight stopped layouts contributed 343.26 mm of the net 447.39 mm increase in absolute longitudinal error across all 108 pairs. Only two of these eight were lost passes. A recovery action could reduce distance error even when a joint pass remains out of reach. This decomposition groups runs by what happened in V108, so it cannot tell us which alternative actions would have been safe.

## What did the fallback change?

The [support model](ANCHOR_LEARNING.md) estimates the chance that a feasible reviewed sequence starts with a learned contact. V108 proposed 16 contacts on each of 108 second searches. When support fell below **64.97%**, it restored the complete set of standard contacts for that search and excluded the generated contacts from detailed verification. The rest of the V108 controller stayed active.

| Scene | V46 passes / 27 | V108 passes / 27 | Fallbacks | Learned contacts executed | Passes after those contacts |
|---|---:|---:|---:|---:|---:|
| Low | 23 | 22 | 1 | 13 | 10 |
| High | 20 | 19 | 2 | 9 | 7 |
| West | 15 | 14 | 11 | 9 | 3 |
| East | 16 | 14 | 11 | 5 | 2 |
| All | 74 | 69 | 25 | 36 | 22 |

Of the 25 fallback searches, 22 came from West and East. The planner withheld 400 learned contacts. For the other 83 searches, the mean predicted support was 76.28% and **57/83 (68.67%)** had a feasible sequence starting with a generated contact. Their Brier score was 0.224. The [shadow search](ANCHOR_CONTROL.md#fallback-decision) reopens the omitted proposals separately to check their feasibility.

![Support estimates by second-push decision with paired placement and drift outcomes](../reference/anchor/support.png)

The [auditor](../anchor_lab/score.py) regenerates the support estimates and all proposed contacts from the frozen model, observed geometry and friction estimate. It matches the body, endpoints and duration after refinement to identify an executed learned action. The screen kept 926 learned proposals. Of 141 reviewed queues starting with them, 113 passed verification. Different queues can share one first command.

| V108 decision after the probe | Starts | V46 passes | V108 passes | Breaches V46 / V108 |
|---|---:|---:|---:|---:|
| Restored standard contacts, including one stop | 25 | 14 | 13 | 3 / 4 |
| Executed a learned contact | 36 | 26 | 22 | 5 / 7 |
| Learned contact feasible, chose a standard contact | 21 | 15 | 17 | 0 / 0 |
| No learned contact feasible, chose a standard contact | 24 | 19 | 17 | 1 / 1 |
| Stopped without fallback | 2 | 0 | 0 | 0 / 0 |

These groups reflect different observations and degrees of difficulty. They do not isolate the effect of the fallback. For example, in [West 002](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=west-2&push=2&term=base#trials) V108 restored the standard contacts and finished 1.03 mm from the goal with 11.25 mm peak drift. V46 missed by 12.31 mm. In [High 010](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=high-10&push=2&term=base#trials) the same rule fired, but V108 missed by 30.50 mm and reached 40.38 mm peak drift. V46 passed.

Both controllers executed a second action on 105 layouts. In 79 of those, at least one endpoint differed by 1 mm or more, or duration differed by at least one physics tick. On the fixed set of verified V108 alternatives, removing every correction to the original ranking changed seven queues and only **four first commands**. The [physical restarts](ANCHOR_CONTROL.md#physical-restarts) compare alternative searches from selected restored states.

### Replaying the second push

For 12 [selected restarts](../reference/anchor/forks/effects.json), restoring the standard contacts produced a different command from admitting the learned pool. With restoration, six branches passed and none breached. With admission, seven passed and one breached. The two branches traded two gains and three losses.

Eight of these starts triggered fallback under the actual policy. In those eight, restoration passed three and admission passed five. The other four tested forced restoration. These deliberately selected contrasts expose a possible tradeoff between placement and drift. They cannot estimate the effect of changing the rule on all 108 layouts.

## Planning time and GPU workload

The slowest V108 decision took 90.90 ms. V46 recorded six calls of 100 ms or more among 490 decisions. The paired reduction in P95 was 21.20 ms [18.16, 25.77]. These times include candidate generation, GPU synchronization and physics verification. They exclude camera acquisition, arm motion, initialization and warm-up.

| P95 planning time | V46 | V108 |
|---|---:|---:|
| All calls with 95% interval | 87.72 ms [84.48, 92.44] | 66.52 ms [62.53, 68.70] |
| Push-two searches | 98.74 ms | 71.82 ms |
| Push-three searches | 78.91 ms | 71.59 ms |
| Push-four searches | 77.51 ms | 60.33 ms |
| Push-five searches | 88.43 ms | 66.20 ms |

V108 made 108 probe decisions, accepted 282 searches, rejected eight and returned 69 early stops. All 290 post-probe searches used [CUDA screening](../vector_lab/sweep.py). Across five hypotheses for each of 19,501 candidates, the GPU evaluated 97,505 approximate responses. The planner retained 10,355 initial candidates.

An angular radius of at least 20° or a predicted probability of at least 15% for an error over 30° increased the next search cap by six. This happened on 17 layouts and retained 90 additional candidates. The reserve only uses the preceding chosen action’s forecast. The 25 fallback searches had a P95 of 82.62 ms versus 71.49 ms on the 83 other second searches. The groups differ in scene and difficulty. The main timing comparison measures the complete planner change.

The 17 searches after an angular warning had a P95 of 76.82 ms. Fifteen selected a target contact, one selected a neighbor and one rejected all options. All 15 target actions requested 15 Hz RGB-D feedback. Applying the [rate rule](../passage_lab/servo.py) to these same plans without the warning would change three requests to 7.5 Hz. The other 12 already met the criteria for 15 Hz.

## Independent ablations

The [ablation study](../reference/anchor/scores/ablate.json) used 12 additional starts, three per family. Each variant ran its own RGB-D loop. The last two columns count starts where only one controller in that comparison passed.

| Variant | Passes / 12 | Breaches | Planning P95 | Variant alone | Full alone |
|---|---:|---:|---:|---:|---:|
| Full V108 | 6 | 4 | 59.35 ms | — | — |
| No fallback | 7 | 2 | 62.87 ms | 3 | 2 |
| No paired update or distillation | 8 | 2 | 61.59 ms | 3 | 1 |
| No angular cost or risk feedback | 8 | 2 | 52.37 ms | 3 | 1 |
| Fixed budget outside fallback | 8 | 1 | 74.37 ms | 2 | 0 |

All four reduced controllers passed more starts than full V108 on this small panel. The fixed budget increased P95 by 15.03 ms. The paired learning control retained reward-weighted replay. Removing the angular cost also disabled its influence on the next search and camera rate.

Only four of the full controller’s 12 second searches used fallback. It passed two of those starts, compared with three passes when fallback was disabled. The two controllers also traded one gain and one loss on the other eight layouts. Differences on those starts show how independent sensing and execution can affect this comparison even when the rule never fires.

## Does predicting contact timing improve orientation?

The [open-loop audit](../reference/anchor/rollout.json) starts V102 and V106 from the same RGB-D measurement and gives each model the same recorded V108 commands without further observations. Replanning matters here. Of 126 windows with at least two planned and two executed commands, just four kept the original second command. None of the 28 comparable three-step prefixes matched. These forecasts evaluate the dynamics along the actions Franka took.

| Horizon | Windows | V106 mean on all | V102 on the same 31 complete sequences | V106 on those 31 | V102 minus V106 on those 31 |
|---|---:|---:|---:|---:|---:|
| 1 | 282 | 6.62° | 6.43° | 6.78° | −0.351° [−0.848, +0.095] |
| 2 | 177 | 10.76° | 14.50° | 15.11° | −0.607° [−1.240, −0.002] |
| 3 | 88 | 14.74° | 16.36° | 17.21° | −0.854° [−1.611, −0.121] |
| 4 | 31 | 16.63° | 16.63° | 16.63° | +0.004° [−0.312, +0.315] |

![SO(3) orientation errors for V102 and V106 on matched commands, with bootstrap intervals](../reference/anchor/rollout.png)

The four-step mean was **16.63° [8.62, 26.46]**. Both models rounded to the same mean at that horizon. V106 had larger errors at steps two and three on the complete sequences. In the 28 four-step windows with contact during at least two pushes, the mean went from 17.70° to 17.61°.

V106 finished below 10° on 22 of 31 windows. The median was 7.76°, but P95 reached 75.56°. Four errors above 30° accounted for 62.3% of the total four-step error. The largest was [West 025](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=west-25&push=5&term=noworld#trials) at 110.29°. The sample exceeded the minimum of 30 complete windows. Its upper confidence limit remained above 10°.

Both models covered 27 of 31 errors at step four with their nominal 90% intervals. V106 increased the mean radius from 30.17° to 40.19°. The [contact analysis](ANCHOR_WORLD.md) examines timing and uncertainty separately. All 117 first-step angular risk estimates used online matched the rebuilt forecasts within 10⁻⁶. The nominal trajectory solver completed 34,680 ticks with no solver fallback or unconverged steps.

## What the comparison measures

The [primary benchmark](../anchor_lab/robot.py) uses 27 fresh layouts each in Low, High, West and East. The objects belong to familiar shape families. Their combinations, friction and approach directions vary together. These trials assess transfer across scene configurations. They cannot isolate a material effect or establish generalization to unseen shapes.

V46 runs first. V108 receives the same assigned reset and goal and uses its own RGB-D measurements. Both controllers have at most five actions including the initial probe. A joint pass requires a final target distance of at most 10 mm and **both neighbors to stay within 20 mm of their own reset centers at every 240 Hz physics tick**. The scorer counts stopped trials and keeps any breach even if the object returns inside the limit.

The [analysis](../anchor_lab/score.py) resamples whole layouts within each family 5,000 times with seed 15137, keeping each pair and its overlapping forecasts together. Intervals are 95% bootstrap intervals unless labeled Wilson. Subgroups are exploratory.

Both policies passed seven of 12 separate [qualification layouts](../reference/anchor/gate/results.json). V108 had two breaches and P95 of 80.50 ms, compared with four breaches and 121.71 ms for V46. The independent panel still fell short of the [automatic promotion criteria](ANCHOR_CONTROL.md#automatic-promotion). The [decision record](../reference/anchor/promotion.json) retains V46.

The [sensor replay](../reference/anchor/scores/replay.json) covers 216 primary executions and 60 ablations. The [source manifest](../reference/anchor/scores/sources.json) indexes 1,219 decisions, 1,021 executed pushes, 642,402 physics ticks and 1,901 servo frames. Qualification, training and restored continuations are separate.

## Recount the trials

The [offline review](../examples/v108-review.zip) requires Python 3.10 or newer. Use a fresh filename for the CSV.

```sh
python -S examples/v108-review.zip
python -S examples/v108-review.zip --csv v108-pairs.csv
```

Extract `inspect.html` and open it locally to filter by fallback, generated contacts, or larger searches after an uncertain forecast. Each pair shows two physical executions. Removing an individual cost in the viewer reranks only the candidates that V108 already reviewed.

This example recounts joint passes from measured distances and verifies which second searches restored every standard contact.

```python
import csv
from collections import Counter

with open("v108-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108
for arm in ("v46", "full"):
    print(arm, sum(float(r[arm+"_final_mm"]) <= 10 and
                   float(r[arm+"_peak_mm"]) <= 20 for r in rows))

for row in rows:
    s = {k.removeprefix("full_push2_"): v for k, v in row.items() if k.startswith("full_push2_")}
    if not s["support"]:
        continue
    standard = int(s["candidates"]) - int(s["generated"])
    fallback = standard > 0 and float(s["support"]) < float(s["cutoff"])
    assert fallback == (s["fallback"] == "True")
    if fallback:
        assert int(s["kept"]) == 0 and int(s["retained"]) == standard
print(Counter(r["generator_outcome"] for r in rows))

def increase(r):
    return abs(float(r["full_longitudinal_mm"])) - abs(float(r["v46_longitudinal_mm"]))

stopped = [r for r in rows if r["full_search_rejected"] == "True"]
print("Rejected searches", len(stopped))
print("Share of net longitudinal increase", sum(map(increase, stopped)) / sum(map(increase, rows)))
```

The ZIP checks the released tables using the Python standard library. The [full reproduction](ANCHOR_CONTROL.md#reproduction) also recomputes RGB-D poses, GPU rankings, physics forecasts and confidence intervals.
