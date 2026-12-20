# V61–V64 · Why did the last push erase a five-layout lead?

[Paired results](CLEARANCE_RESULTS.md) · [Original footage and replays](CLEARANCE_VIDEO.md) · [Step through a loss](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#clearance) · [Reproduction](CLEARANCE_REPRODUCE.md)

By the fourth push, V64 had 54 passes and V46 had 49. On the last push they recovered 10 and 15 respectively. Both finished at 64/108. The two sets of unfinished tasks differ. On the 20 layouts where *both* arms still needed a correction and had kept their neighbors within bounds, each recovered six. They could be in different poses even on those layouts.

We ran two additional **offline** comparisons after freezing the study. The first asks what more proposals buy on an identical observation. The second switches planners while preserving the entire prefix that brought each arm to its last decision. The comparisons use forecasts. Only the original trajectories and [physical ablations](CLEARANCE_RESULTS.md) measure executed outcomes.

## What does the controller change?

1. **Opening descent.** The [V61 guard](CLEARANCE_PROBE.md) checks a signed 2D separating-axis gap between the paddle and every registered tile. Below an 8 mm margin, it can back up in 2 mm increments, shorten the drive or change approach. It ranks clear probes using the existing information and motion model, and stops if none pass. The [historical stress test](CLEARANCE_STRESS.md) isolates this rule.
2. **Contact search.** On pushes four and five, [V62](../clearance_lab/search.py) steers from the goal direction away from the nearest obstruction, with extra bias after 12 mm neighbor drift. It tests nine angles, seven lateral offsets and two friction-adjusted drive lengths. A 6 mm approach screen and per-heading selection admit at most 13 and 24 additional target commands, respectively. The final review budget increases to seven. Extra proposals can displace earlier finalists.
3. **Terminal forecast.** A [three-output network](CLEARANCE_LEARNING.md) predicts long-term return, policy preference and eventual joint success. The controller centers the probability over feasible finalists and clips the difference at ±0.5. The largest possible probability adjustment is 4.5 mm of cost on push four and 2.5 mm on push five. The arm executes one action and replans from updated observations. A probability cannot override the physical feasibility check.
4. **Updates and selection.** [Failure branches](CLEARANCE_BRANCH.md) and two exploration rounds feed the learner. The retention check rejected both updates. A separate [qualification record](../reference/clearance/qualify/promotion.json) kept V46 active. The challenger must beat V46, pass at least seven of ten, have no more neighbor breaches, execute all probes without early contact and stay below 100 ms search p95. The [rejected-model diagnostic](CLEARANCE_SHADOW.md) cannot alter selection.

## Did broader search find a route to the goal?

The [proposal checker](../clearance_lab/opportunity.py) reads every late V64 search, reconstructs the action history, pose observations, probe impulses and planned follow-up, and verifies the logged full search. It repeats the search with extra proposals and review slots switched off. All three learned heads stay active. A **predicted hit** requires some feasible finalist to place the target within 10 mm at the end of its predicted sequence.

| Decision | Searches | Feasible plans, compact → V64 | States with a predicted hit, compact → V64 | Changed first command |
|---|---:|---:|---:|---:|
| Fourth | 63 | 248 → 250 | 30 → 29 | 12 |
| Fifth | 35 | 156 → 215 | 11 → 11 | 10 |

On push four, V64 reduced searches with no feasible finalist from four to three. In [High 023](../reference/clearance/paired/high/full-023.json) the best predicted terminal error changed from 8.02 to 12.70 mm. The executed V64 episode finished at 10.13 mm. The outcome under compact search on this same prefix is unknown.

On push five, **all 35 searches found a feasible plan**. Both methods forecast a hit on the same 11 states. V64 actually passed nine of those 11 and one of the remaining 24. A forecast just beyond the threshold can still work. In [East 008](../reference/clearance/paired/east/full-008.json) the best prediction was 10.22 mm and the measured error was 9.74 mm.

## Did the new probability change decisions?

On the 35 fifth searches the mean predicted chance of a joint pass was 23.47%, with ten actual passes (28.57%) and Brier score 0.07194. The [fixed-finalist audit](../reference/clearance/ranking.json) removed the probability term alone across all **301** executed post-probe choices. Zero first commands changed. Removing the value adjustment alone changed two and removing the policy adjustment alone changed five. Removing all three changed eight. The joint effect depends on the gaps between candidates' scores.

This makes the small physical ablation particularly easy to overinterpret. The full policy and the nominal seed control used identical retained weights. Both passed seven of twelve layouts, yet had four and two breaches, respectively. A single extra pass relative to the probability ablation cannot establish a benefit from the new head. A stronger test would measure whether the forecast can identify useful fourth-push branches *before* the candidate pool is narrowed.

## Which matters more, the last planner or its starting state?

The [crossover checker](../clearance_lab/crossover.py) hands each recorded four-push history to both planners. A column counts states with a predicted hit in the respective search. Every original decision must first reproduce. The stored follow-up and estimated material history travel with the recorded trajectory.

| Four-push history | Searches | Both predict a hit | V46 alone | V64 alone | Neither |
|---|---:|---:|---:|---:|---:|
| V46 | 35 | 20 | 1 | 0 | 14 |
| V64 | 35 | 11 | 0 | 0 | 24 |

The two planners agree on hit availability for 69 of 70 observed histories. [West 001](../reference/clearance/paired/west/v46-001.json) is the exception. On the V46 history, V46 forecasts an 8.84 mm best miss and V64 forecasts 10.67 mm. The table includes every recorded search. In East 024, V46 searched even though the measured fourth-push error was already 9.90 mm. Excluding this solved state leaves 20 of 34 pending V46 cases with a predicted hit.

**Next test.** Branch before the fourth push, execute several alternatives on the same restored state, then let each branch finish. Score how often the next state admits a verified 10 mm hit and whether the actual fifth push succeeds. The crossover suggests a test of earlier positioning. It cannot show that a different prefix would rescue a particular failure. Both planners share model assumptions and can miss the same contact.

## Recheck these numbers

Use the [analysis environment](CLEARANCE_REPRODUCE.md) with the native verifier. The checks read [paired search records](../reference/clearance/opportunity.json) and [crossover records](../reference/clearance/crossover.json). They do not change the qualification gate, action logs or timing.

```sh
python -m clearance_lab.opportunity reference/clearance
python -m clearance_lab.crossover reference/clearance
```
