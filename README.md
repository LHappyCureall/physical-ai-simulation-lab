# Physical AI Simulation Lab

**What can a robot learn from a push?** This lab connects Newton–Krylov contact solvers, differentiable rigid-body dynamics and robot world models. The experiments follow the same question from a single contact impulse to closed-loop Franka control in Isaac Sim.

[English project site](https://lhappycureall.github.io/physical-ai-simulation-lab/) · [中文说明](docs/README.zh-CN.md) · [Experiment index](docs/EXPERIMENTS.md) · [Contribute](CONTRIBUTING.md) · [Cite](CITATION.cff) · [MIT](LICENSE) · [Reuse and BibTeX](docs/REUSE.md)

## V173–V176 · Can Franka recover after braking?

**[Watch a lateral recovery](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html?film=side#film)** · [Replay the short push](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#priority) · [Explore 108 layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#trials) · [Results](docs/REGAIN_RESULTS.md) · [Reproduce](docs/REGAIN_CONTROL.md) · [Offline review](examples/v176-review.zip)

[![High 007 in Isaac Sim. Franka changes the contact direction on push four.](reference/regain/film-side.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html?film=side#film)

Franka can now estimate where the target will stop, generate a short follow-up or change the contact direction, and compare actions using returns from repeated execution. On the same 108 layouts V176 passed **53**, V172 passed **48** and V148 passed **53**. Neighbor violations fell from 15 with V172 to 9 with V176. The new policy did not qualify for promotion.

Planning P95 was **83.65 ms**. Across 50 complete sequences the mean four-step rotation error was **13.31°**. One offline visual restart brought it to 7.73° in a separate feedback experiment. [Inspect the rotation errors](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#rotation).

## V169–V172 · When should Franka brake?

**[Watch the active brake](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film)** · [Compare 16 replays and 48 camera pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html#braking) · [Explore all 108 layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html#trials) · [Results](docs/PULSE_RESULTS.md) · [Reproduce](docs/PULSE_CONTROL.md) · [Offline review](examples/v172-review.zip)

[![East 010 in Isaac Sim. A visual warning limits the commanded push.](reference/pulse/film-brake.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film)

V172 and V168 each passed **59 of 108 new layouts**. In the same trials, V172 reduced neighbor violations from 14 to 8 and planning P95 from 68.63 to 65.63 ms. The earlier V148 reference passed 60. The challenger did not qualify for promotion.

Franka saw 42 of 46 extreme events coming. Four-step open-loop rotation error averaged 12.94° on the 46 complete sequences. A separate offline experiment with a later observation averaged 7.15°. [Compare the forecasts](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html#extremes) or [watch the second-push camera schedule](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=clock#film).

## V165–V168 · What happens after the next push?

**[Watch Franka correct a push](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=joint#film)** · [Inspect repeated returns](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#forks) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#trials) · [Report](docs/CARRY_RESULTS.md) · [Reproduce](docs/CARRY_CONTROL.md) · [Offline review](examples/v168-review.zip)

[![Franka adjusting the second push on High 016](reference/carry/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=joint#film)

**V168 passed 50 of 108 new layouts, three fewer than V148.** This experiment combines multistep value learning from 304 physical continuations, lateral and forward compensation, and memory of extreme rotations. The controller remains experimental. Planning P95 was 70.17 ms.

During occlusions, mean XY error fell from 1.25 to 0.65 mm. The four-step open-loop rotation error averaged 13.29°. [Seven severe errors](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#extremes) accounted for 56% of the sum. A separate offline experiment that allowed one later observation averaged 7.99°.

## V161–V164 · Does a better push work twice?

**[Watch the third push](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?film=joint#film)** · [Replay the same contact twice](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#forks) · [Inspect 108 trials](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#trials) · [Results](docs/EVIDENCE_RESULTS.md) · [Reproduce](docs/EVIDENCE_CONTROL.md) · [Offline review](examples/v164-review.zip)

[![Franka repeats a third-push choice in the Low 010 layout](reference/evidence/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?film=joint#film)

**Fewer neighbor violations, unchanged joint success.** V164 and V148 both passed 54 of 108 new layouts. Six gains offset six losses. Neighbor violations fell from 14 to 11. The learned price changed 16 third-push choices. [Compare two repeated wins with two repeated losses](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#impact) to see which effects survived new camera observations.

Franka requested 428 additional RGB-D frames and anticipated 44 of 47 extreme events. Overall planning P95 reached 75.96 ms, with the second decision still at 91.47 ms. Mean four-step open-loop rotation error was 13.77°. An offline test allowing one later observation reached 8.58°. The candidate remains experimental.

## V157–V160 · Did learning improve the third push?

**[Watch Franka change a contact](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)** · [Compare historical branches](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#forks) · [Replay the learned actions](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#impact) · [Explore all 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#trials) · [Report](docs/CHOICE_RESULTS.md) · [Reproduce](docs/CHOICE_CONTROL.md) · [Offline review](examples/v160-review.zip)

[![High 019 in Isaac Sim, showing the third contact on V148 and V160](reference/choice/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)

**The new return model changed four executed third pushes.** Replaying the same physical histories with the learning term switched off produced different commands in all four cases, yet each retained its pass or fail outcome. V157 collected 174 trajectories to train and check the policy. V158 learned a confidence margin, V159 updated the rotation forecast using visual history, and V160 switched among three feedback modes.

V160 passed **71/108** new layouts (65.74%) against 73/108 for V148. Planning P95 was **71.55 ms** over 479 calls. The four-step mean was **11.47°** on 33 complete sequences. The candidate did not qualify for promotion. [View the camera recordings](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=studio#film) or [inspect the qualification checks](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#routes).

## V153–V156 · When should Franka switch back?

**[Watch the comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film)** · [24 high-friction pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#forks) · [Inspect the policy decisions](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#routes) · [All 108 tests](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#trials) · [Results](docs/STEADY_RESULTS.md) · [Reproduce](docs/STEADY_CONTROL.md) · [Offline review](examples/v156-review.zip)

[![V148 and V156 executing a push after the same probe](reference/steady/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film)

**All four scenes kept V148 after qualification.** We also ran the V156 challenger on every independent layout. It gained 5 passes and lost 9, finishing at **64/108 (59.26%)** against 68/108 for V148. Planning P95 was **72.54 ms** over 478 decisions. V46 remains the default.

The learned return changed 41 second-push candidate costs without changing the top choice. None of the 312 unblocked third-push candidates cleared the uncertainty margin. [Trace the decisions](reference/steady/scores/credit.json), compare a [gain](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=gain#film) and a [loss](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=loss#film), or inspect the [separate rollback drill](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#drill).

## V149–V152 · Which push should Franka try next?

**[Watch the two-axis correction](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=joint#film)** · [Compare 24 pairs of physical branches](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html#forks) · [Explore 108 tests](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html#trials) · [Results](docs/BELIEF_RESULTS.md) · [Reproduce](docs/BELIEF_CONTROL.md) · [Offline review](examples/v152-review.zip)

[![Recorded V148 and V152 trials during the second push in Isaac Sim](reference/belief/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=joint#film)

**Better position estimates did not yield more successful pushes.** Recursive RGB-D filtering cut mean visible servo position error from 0.262 to 0.108 mm. With 20 historical pairs used to learn and four held out, V152 passed **67/108** new layouts (62.04%) against 74/108 for V148. [One layout improved](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=gain#film) and [eight regressed](reference/belief/scores/changes.json).

Planning P95 was **72.14 ms** over 472 calls and 81.76 ms on the second push. On 40 complete four-command sequences, mean rotation error was **14.77°** with the new predictor and 14.51° with V148. V46 remains the default. [Watch a regression](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=loss#film) or [see the four studio cameras](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=studio#film).

## V145–V148 · Can we replay a collision?

**[Watch Franka brake and steer](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=early#film)** · [Compare four restart methods](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html#reset) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html#trials) · [Results](docs/REPEAT_RESULTS.md) · [Reproduce](docs/REPEAT_CONTROL.md) · [Offline review](examples/v148-review.zip)

[![Four recorded Franka trials in Isaac Sim](reference/repeat/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=studio#film)

Replaying the probe from a fresh world recovered the uninterrupted second push in **36/36 fixed-command repeats**. With fresh RGB-D feedback, all 12 same-policy repeats agreed on pass or fail, though their physical paths differed. [Track the first divergence](reference/repeat/scores/twins.json).

Franka passed **79/108** new layouts (73.15%) against 75/108 for a matched V144 run. Planning P95 fell from 72.01 to **67.66 ms**. Mean four-step error was **16.02°** across 34 complete sequences. Five large turns accounted for 61% of the error. V46 remains the default. [Watch a gain](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=gain#film) and [a regression](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=loss#film).

## V141–V144 · Can Franka brake in time?

**[Watch the brake and replan](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film)** · [Compare 60 failure branches](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?fork=east-17#forks) · [108 paired starts](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html#trials) · [Results](docs/BRAKE_RESULTS.md) · [Reproduce](docs/BRAKE_CONTROL.md) · [Offline review](examples/v144-review.zip)

[![Franka responds to a live RGB-D warning on East 020](reference/brake/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film)

In [East 020](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?contact=east-20-2#drift), a forecast of 20.25 mm triggered a 2.64 mm reduction in forward travel request. Recovery changed the next contact, but the robot still missed the goal. We combined [visual braking](docs/BRAKE_STOP.md), [angular reversal learning](docs/BRAKE_SPIN.md) and a [risk-sensitive critic](docs/BRAKE_POLICY.md) trained with [60 physical continuations](docs/BRAKE_BRANCHES.md).

V140 and V144 each passed **71/108 (65.74%)** in four simulated scenes. Three layouts improved and three regressed. Neighbor violations fell from nine to eight. Planning P95 rose from 83.75 to **86.81 ms**. [Four-step orientation error](docs/BRAKE_WORLD.md) averaged **14.93°** over 31 sequences versus 15.77° for V139 on the same commands. In the High scene it rose from 14.12° to 14.22°. The [promotion rule](reference/brake/promotion.json) kept V46 as the default. Tests used new layouts and familiar shape families in Isaac Sim.

## V137–V140 · From contact to lift

**[Watch the paired replay](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film)** · [Inspect 271 strokes](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#drift) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#trials) · [Results](docs/PHASE_RESULTS.md) · [Reproduce](docs/PHASE_CONTROL.md) · [Offline review](examples/v140-review.zip)

[![Two Franka rollouts with a measured peak of 36.96 mm on West 002](reference/phase/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film)

In [Low 017](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?contact=low-17-2&moment=3#drift) a neighbor crossed the 20 mm limit while Franka lifted. The [contact model](docs/PHASE_CONTACT.md) forecasts all three bodies through push, lift and settling. We combined [calibrated risk](docs/PHASE_RISK.md), [three rounds of constrained offline learning](docs/PHASE_POLICY.md) and [angular reversal estimates](docs/PHASE_SPIN.md) with adaptive search in the robot's planner.

On 108 new paired layouts in Isaac Sim, V140 passed **69/108** and V136 passed **64/108**. Ten failures became passes and five passes became failures. Planning P95 was **67.46 ms**. Neighbor violations fell from 13 to 10, but the model [predicted a peak below 20 mm](docs/PHASE_EFFECTS.md) for all ten violations.

[Four-step rotation error](docs/PHASE_WORLD.md) averaged **16.53°** across 32 complete sequences, with a 95% interval of 11.83° to 22.28°. On the same inputs V135 averaged 17.54°. All six errors above 30° occurred in the high-friction scene. The [release check](reference/phase/promotion.json) kept V46 as the default. The test covers fresh layouts and new combinations of familiar shapes with calibrated RGB-D cameras in simulation.

## V133–V136 · Four millimeters at contact

**[Watch three continuations](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=branch#film)** · [Compare all 24 checkpoints](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#branches) · [Inspect nine learned actions](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#drift) · [108 paired trials](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#trials) · [Reproduce](docs/PIVOT_CONTROL.md) · [Offline review](examples/v136-review.zip)

[![Three measured Franka branches from one post-second-push state](reference/pivot/branch-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=branch#film)

On one restored start a 4 mm shift rescued a failed push. Across 24 historical starts only **one of eight** failed center commands could be rescued by either shift. We used [72 physical continuations](docs/PIVOT_BRANCHES.md) to fit a [lateral response](docs/PIVOT_LATERAL.md) and train a [contact policy](docs/PIVOT_POLICY.md) over three rounds of experience replay.

On [108 new layouts](docs/PIVOT_RESULTS.md) V136 passed **74/108** versus **75/108** for V132. Planning P95 fell from 64.26 to **61.23 ms**. The policies reached the goal equally often. V136 recorded one extra neighbor violation overall. [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=high#drift) shows how a 9.37 mm prediction became 27.16 mm of drift during lift.

[Three angular momentum hypotheses](docs/PIVOT_WORLD.md) reduced mean orientation error from 17.23° to **16.13°** on 30 identical four-push windows. The upper 95% bound was 23.77°. The [release rule](reference/pivot/promotion.json) kept V46 as the default. These are simulation results with colored tabletop pieces and a calibrated RGB-D setup.

## V129–V132 · Seeing past the arm

**[Watch the two cameras](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film)** · [A gain](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=action#film) · [A regression](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#trials) · [Results](docs/FOCUS_RESULTS.md) · [Reproduce](docs/FOCUS_CONTROL.md) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v132-review.zip)

[![Franka viewed from two calibrated cameras during a recorded approach](reference/focus/vision-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film)

During the second approach in [East 005](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?layout=east-5&push=2#vision), the overhead view lost all three poses. An oblique camera recovered every one on the same physics tick. Across 308 approaches it supplied 339 missing poses, plus 2808 during servo feedback. To measure what changed after the probe, both controllers continued from the **same measured first push**.

| Same 108 new starts | Joint passes | Drift breaches | Push 2 P95 | All planning P95 |
|---|---:|---:|---:|---:|
| V128 | 66 (61.11%) | 14 | 111.21 ms | 96.63 ms |
| V132 | 59 (54.63%) | 15 | 95.68 ms | 80.69 ms |

V132 gained 7 passes and lost 14 (exact paired *p* = 0.189). The new controller finished outside the goal with a predominantly lateral error and no drift breach on 24 layouts. Planning includes approach decisions and excludes registration, rendering, servo feedback and motion. The [learned update](docs/FOCUS_EFFECTS.md) changed three early proposals on fixed candidate sets.

On 42 complete sequences with the same executed commands, four-step mean rotation error changed from 16.28° to 16.51°. The [V131 forecast](docs/FOCUS_WORLD.md) expected 7.81 errors over 30° and recorded 8. The release rule kept V46 as the default. Browse the [probe repeats](docs/FOCUS_PROBE.md), [offline reinforcement learning](docs/FOCUS_POLICY.md), [angular model](docs/FOCUS_TRAINING.md) and [six ablations](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#checks).

## V125–V128 · Can Franka stop before contact?

**[Watch the paired run](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=action#film)** · [Watch a regression](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=regression#film) · [See a withdrawal](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retry#film) · [Inspect RGB-D](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision) · [Results](docs/DESCENT_RESULTS.md) · [Reproduce](docs/DESCENT_CONTROL.md#reproduce) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v128-review.zip)

[![Simulated Franka controllers on the same initial layout](reference/descent/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=action#film)

A neighbor once crossed its 20 mm limit **175 ms before the push began**. [Rotate the recorded scene](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#sweep) to see why a vertical path missed the risk. V128 sweeps the paddle along a fitted 3D trajectory, prices tilt and rotation uncertainty, then checks the approach with RGB-D and joint encoders. In Low 021 it withdrew and switched contacts. Predicted clearance rose from 1.89 to 14.81 mm. Both controllers passed that layout.

| Same 108 new starts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V124 | 73 (67.59%) | 12 | 73.20 ms |
| V128 | 60 (55.56%) | 18 | 89.62 ms |

V128 gained 3 passes and lost 16 (exact paired *p* = 0.004). It withdrew 4 times and executed 4 replacement pushes. Planning includes the new decision and replacement search. It excludes image registration, rendering, servo feedback and travel. On 33 complete sequences with identical V128 actions, [four-step rotation error](docs/DESCENT_WORLD.md) changed from 20.05° to 18.89°. All three targets remain open. V46 stays the default.

[Scan 21 nearby approaches](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#boundary) at one historical start. A vertical path flagged 5 of 14 measured contacts. The fitted sweep flagged 13. The independent V124 panel contained zero descent contacts after the probe, so detection on new positives remains unmeasured. Of 18 V128 drift breaches, 15 began during pushing and three during lifting.

[Compare 24 executed action pairs](docs/DESCENT_LEARNING.md), [test a different clearance on recorded V124 pushes](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#shadow) or [review the six physical controls](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#controls). The [controlled withdrawal](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retreat#film) uses a historical start and is excluded from the independent scores.

## V121–V124 · Can Franka anticipate a collision?

**[Watch East 008](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=action#film)** · [Watch a tip at ⅛ speed](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=tip#film) · [Where V120 won](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=regression#film) · [Inspect 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#trials) · [Results](docs/GUARD_RESULTS.md) · [Reproduce](docs/GUARD_CONTROL.md#reproduction) · [Portable review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v124-review.zip)

[![Two Franka controllers approach the yellow target in East 008](reference/guard/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=action#film)

In East 008 both controllers placed the target within 10 mm. Only V124 kept both neighbors inside their 20 mm limits. In East 015 the new policy fell short. Use the [contact comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#early) to see when learning from earlier outcomes changed a command.

| Same 108 new layouts | Joint passes | Breaches by push three | Breaches at any time | Planning P95 |
|---|---:|---:|---:|---:|
| V120 | 67 (62.04%) | 14 | 18 | 69.93 ms |
| V124 | 70 (64.81%) | 13 | 19 | 71.87 ms |

Twelve trials improved and nine regressed (exact paired test *p* = 0.664). The new controller met the latency target but missed the 75% success goal and added one drift breach. Planning excludes sensing and execution. [Four-step orientation error](docs/GUARD_WORLD.md) rose from 14.04° to 14.52° on 30 complete sequences under the same V124 commands. V46 remains the default.

[Forty paired interventions](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#learning) trained the policy. Removing the [paired update](docs/GUARD_LEARNING.md) changed eight of 201 early choices on fixed candidate sets. The warning rule caught only one of 13 early breaches. [Move the warning threshold](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#thresholds) to inspect the trade-off between missed contacts and extra alerts. This recount leaves the original actions unchanged.

## V117–V120 · What should Franka do with two pushes left?

**[Watch the fifth push change](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?film=action#film)** · [Watch a regression](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#trials) · [Results](docs/FINALE_RESULTS.md) · [Reproduce](docs/FINALE_CONTROL.md#reproduction) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v120-review.zip)

[![Franka moving a neighbor on the fourth push and reaching the goal on the fifth in West 001](reference/finale/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?film=action#film)

On West 001, Franka nudged a neighbor on push four. A fresh RGB-D image moved the planned endpoint of the last push by 9.24 mm. The target finished 7.22 mm from the goal. Across the study, the controller chose 11 two-push plans. Eight reached the fifth push and all eight changed after sensing.

| Same 108 new layouts | Joint passes | Neighbor breaches | Planning P95 |
|---|---:|---:|---:|
| V116 | 64 (59.26%) | 14 | 65.85 ms |
| V120 | **72 (66.67%)** | 15 | **64.23 ms** |

V120 gained 12 passes and lost four. The increase of 7.41 percentage points is uncertain (exact paired test *p* = 0.077). It missed the 75% target and regressed on a separate qualification set. V46 remains the default. Planning time excludes sensing and arm motion.

[Compare 34 training branches](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#learning) to see how [discounted return](docs/FINALE_VALUE.md) enters planning. The [3D angular model](docs/FINALE_WORLD.md) reduced mean four-step error from 13.60° to 13.07° on 27 complete trajectories under identical commands. [Inspect the two largest misses](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#forecast) and see what changed after a new observation.

## V113–V116 · Can Franka recover earlier?

**[Watch the fourth push](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=action#film)** · [See a failure](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=regression#film) · [Early contact](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=retry#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#trials) · [Results](docs/RESERVE_RESULTS.md) · [Reproduce](docs/RESERVE_CONTROL.md#reproduction) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v116-review.zip)

[![Franka reaching the goal on East 026 in Isaac Sim](reference/reserve/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=action#film)

A [learned estimate](docs/RESERVE_REACH.md) tells Franka when it may be running out of pushes. The controller can try new contacts on pushes three and four. It checks neighbor motion through release and requests 15 or 30 Hz RGB-D updates. The [interactive view](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#release) lets you follow both neighbors at 240 Hz, then switch between three predictions of angular momentum.

| Same 108 new layouts | Joint passes | Neighbor breaches | Planning P95 |
|---|---:|---:|---:|
| V112 | 72 (66.67%) | 14 | 73.92 ms |
| V116 | **74 (68.52%)** | **10** | **71.94 ms** |

V116 gained eight passes and lost six. The paired 95% interval for the difference spans −4.63 to +8.33 percentage points. Ten of the eleven early contacts met the immediate progress quota, but only four of those trials passed. The [angular model](docs/RESERVE_WORLD.md) averaged 14.68° after four steps on 23 complete sequences. Success and rotation missed the promotion thresholds. V46 remains the default. The previous V112 experiment below used different layouts.

## V109–V112 · Can Franka recover a stalled push?

**[Watch a V112 win](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=action#film)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=regression#film) · [See a short retry](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=retry#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials) · [Results](docs/RESCUE_RESULTS.md) · [Reproduce](docs/RESCUE_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v112-review.zip)

[![Paired Franka execution in Isaac Sim](reference/rescue/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=action#film)

After an empty search, Franka tries a verified short push within the five-action budget. The [new controller](docs/RESCUE_CONTROL.md) uses angular momentum estimates to adjust RGB-D feedback. It keeps learned strokes in the search when their predicted feasibility is low. The four test scenes use fresh layouts and new combinations of familiar shapes.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 65/108 (60.19%) | 13 | 90.57 ms |
| V112 | 76/108 (70.37%) | 15 | 74.08 ms |

V112 gained 17 passes and lost six relative to V46. The change was +10.19 percentage points with a paired 95% interval of +1.85 to +18.52. Of 469 planning calls, 467 finished in under 100 ms. All four [short retries](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=retry#film) closed distance immediately. None of the four trials passed. The overall gain came from other layouts.

[Four-step rotation error](docs/RESCUE_WORLD.md) averaged 12.70° over 29 complete trajectories. The stability rule requires at least 30 windows with the upper 95% confidence limit below 10°. Neighbor drift also exceeded V46's breach count. **V46 remains the default.**

## V105–V108 · When should Franka fall back?

**[Watch a V108 win](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?film=action#film)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#trials) · [Results](docs/ANCHOR_RESULTS.md) · [Reproduce](docs/ANCHOR_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v108-review.zip)

[![Paired Franka execution in Isaac Sim](reference/anchor/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?film=action#film)

[V105–V108](docs/ANCHOR_CONTROL.md) asks when to set learned contacts aside. After a probe, Franka estimates whether any generated stroke can start a verified plan. Below a learned threshold it restores all conventional candidates. A forecast of uncertain rotation can increase the next search budget and request faster RGB-D feedback. These four scenes use new combinations of familiar shapes.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 74/108 (68.5%) | 9 | 87.72 ms |
| V108 | 69/108 (63.9%) | 12 | 66.52 ms |

All 467 V108 planning calls finished in under 100 ms. The controller [restored the conventional pool](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#forks) on 25 starts. It gained six passes and lost eleven relative to V46. The paired change was −4.63 percentage points with a 95% interval of −12.04 to +2.78. **V46 remains the default.**

The [offline check](docs/ANCHOR_CONTROL.md#what-did-the-fallback-exclude) found a feasible learned plan on 22 of the 25 withheld starts. Reopening changed 17 decisions. In 12 selected physical comparisons the conventional pool passed six times and the open pool seven times.

[Four-step rotation error](docs/ANCHOR_WORLD.md) averaged 16.63° over 31 complete trajectories. Both V102 and V106 round to the same value. Starting from a fresh observation before push four reduced mean error at the same endpoint to 3.31° over two steps. The four-step goal of 10° remains open.

## V101–V104 · Can Franka learn where to push?

**[Watch a learned contact](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?film=action#film)** · [See a failure](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#trials) · [Results](docs/VECTOR_RESULTS.md) · [Reproduce](docs/VECTOR_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v104-review.zip)

[![Franka executes a learned second push in Isaac Sim](reference/vector/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?film=action#film)

After a probe, a learned policy proposes strokes for the target and a nearby object. A batched GPU model screens each stroke under five response hypotheses. The contact solver checks shortlisted plans and the controller uses RGB-D feedback to replan. The [interactive view](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#trials) shows which contacts survived screening and which one the arm executed.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 64/108 (59.3%) | 16 | 90.10 ms |
| V104 | 59/108 (54.6%) | 22 | 68.03 ms |

All 470 V104 planning calls finished in under 100 ms. Franka used a generated second push on 46 starts. V104 gained 13 passes and lost 18 relative to V46. The paired 95% interval for the change was −14.81 to +5.56 percentage points. V46 remains the default.

[Four-step rotation error](docs/VECTOR_WORLD.md) averaged 14.15° over 29 complete windows. This misses the 10° goal and the minimum of 30 windows for the stability check. The four scenes use independent resets and new combinations of familiar shapes. [Training branches](docs/VECTOR_LEARNING.md) and [12 held-out restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#forks) are separate from the primary counts.

## V97–V100 · Which object should Franka push next?

**[Watch a V100 win](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?film=action#film)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#trials) · [Physical restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#forks) · [Results](docs/TANDEM_RESULTS.md) · [Reproduce](docs/TANDEM_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v100-review.zip)

[![Side-by-side Franka control in Isaac Sim](reference/tandem/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?film=action#film)

After one probe, Franka decides whether to move a neighbor or push the target. The V100 controller predicts the final outcome of each second contact using experience from executed simulator branches. It also scores angular risk, target placement and neighbor motion on a shared physical model.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 67/108 (62.0%) | 21 | 97.71 ms |
| V100 | 65/108 (60.2%) | 18 | 103.58 ms |

A pass requires final target error ≤10 mm and both neighbors within 20 mm of reset at every physics tick. P95 includes rejected searches and early stops, excluding camera acquisition and execution. Four-step rotation error averaged **12.63°** on 41 complete windows (95% interval 9.15–16.44°). The 90% angular radius covered 38/41 outcomes, up from 34/41 with V95. Peak neighbor drift fell by 1.39 mm on average. V100 gained eight layouts and lost ten. The 95% interval for the success-rate change spans −9.26 to +5.56 percentage points. V46 stays active.

## V93–V96 · Can a side push save the placement?

**[Watch a V96 win](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?film=action#film)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#trials) · [Physical restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#forks) · [Results](docs/LATERAL_RESULTS.md) · [Reproduce](docs/LATERAL_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v96-review.zip)

[![Side-by-side Franka control in Isaac Sim](reference/lateral/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?film=action#film)

After two pushes, V96 generates new lateral and oblique contacts. It uses predicted lateral error, rotation uncertainty and returns from paired simulator branches to rank the actions that pass five physical checks.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 66/108 (61.1%) | 16 | 83.24 ms |
| V96 | 71/108 (65.7%) | 16 | 89.99 ms |

A pass requires final target error ≤10 mm and both neighbors within 20 mm of reset at every physics tick. P95 includes rejected searches and early stops, excluding camera acquisition and execution. Four-step rotation error averaged **12.57°** on 37 complete windows (95% interval 8.66–16.65°). Mean absolute lateral error fell from 9.35 to 7.26 mm. V96 gained 12 layouts and lost seven. The 95% interval for the success-rate change spans −2.78 to +12.04 percentage points. V46 remains active.

## V89–V92 · Can push four set up push five?

**[Watch a V92 win](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=action#film)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=regression#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#trials) · [Physical restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#forks) · [Results](docs/RELAY_RESULTS.md) · [Reproduce](docs/RELAY_CONTROL.md#reproduction) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v92-review.zip)

[![Side-by-side Franka control in Isaac Sim](reference/relay/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=action#film)

V92 keeps V46's probe and contact solver. A learned model estimates the effect of contact on nearby objects, forecasts spin and scores whether the fourth push leaves a reachable finish. If all plans fail verification, Franka searches for a shorter contact within the original five-push limit.

| Isaac Sim · 108 paired layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 73/108 (67.6%) | 14 | 79.64 ms |
| V92 | 67/108 (62.0%) | 18 | 91.42 ms |

A pass requires final target error ≤10 mm and both neighbors within 20 mm of reset at every physics tick. P95 includes rejected searches and retries, excluding camera acquisition and execution. Four-step rotation error averaged **16.10°** on 29 complete windows (95% interval 9.85–23.86°). V92 gained six layouts and lost 12. Its median rotation error was 7.53°, but the worst two cases exceeded 69°. V46 remains active.

## V85–V88 · Can Franka recover from a risky push?

**[Watch a V88 win](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=action#recovery)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=regression#recovery) · [Explore 108 layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#atlas88) · [Results](docs/RECOVERY_RESULTS.md) · [Reproduce](docs/RECOVERY_REPRODUCE.md) · [Review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v88-review.zip)

[![A recorded Isaac Sim trial where V88 alone passes](reference/recovery/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=action#recovery)

Franka has five pushes, including a probe, to place an unfamiliar object within 10 mm of the goal. Neither neighbor may move more than 20 mm from its starting position at any physics tick. V85 estimates drift risk before push two. V86 predicts spin reversals and balances angular impulses. V87 learns from 13 pairs of physical restarts. V88 tests the resulting controller on four unseen shapes.

| Isaac Sim · 108 matched layouts | Joint passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 | 66/108 (61.1%) | 9 | 92.67 ms |
| V88 | 52/108 (48.1%) | 14 | 87.57 ms |

V88 gained five layouts and lost 19 against V46. At the 20% warning threshold, the online risk estimate missed all six second-push breaches. The [separate contact model](docs/RECOVERY_LEARNING.md#second-push-contact) detected 70 of 73 contacts. Most contacts stayed within bounds. The four-step mean rotation error was **10.17°** across 50 complete windows (95% interval 7.16–13.91°). Both controllers passed 5 of 12 separate qualification layouts. The [promotion rules](docs/RECOVERY_CONTROL.md#promotion) kept V46 active. Planning includes rejected calls and stops, excluding camera acquisition and arm motion.

## V81–V84 · When should Franka shorten a push?

**[Watch a V84 win](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=action#bound)** · [Watch a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=regression#bound) · [Explore 108 layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#bound) · [Reproduce](docs/BOUND_REPRODUCE.md) · [Audit with standard Python](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v84-review.zip)

[![Franka pushing in the High 004 trial](reference/bound/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=action#bound)

Franka gets five pushes, including a probe, on four unseen target shapes in Isaac Sim. A pass requires a finish within 10 mm and both neighbors within 20 mm of reset at every physics tick.

| [108 paired layouts](docs/BOUND_RESULTS.md) | Passes | Drift breaches | Planning P95 |
|---|---:|---:|---:|
| V46 baseline | 46/108 | 20 | 110.42 ms |
| V84 experimental | 36/108 | 24 | 89.45 ms |

**V46 remains the default.** V84 was faster, won 10 layouts the baseline missed and lost 20 that it passed. The timer includes probes and stops and excludes sensing and motion. [Fifteen of 24 breaches](docs/BOUND_CONTROL.md) began on the second push. Of the 52 layouts still needing progress after four pushes, the new model rejected 29 finishes the old model considered reachable. None of those 29 passed.

The [V82 rotation model](docs/BOUND_WORLD.md) changed six of 284 commands compared with V78 on the same verified candidates. Four-step rotation error was 9.52° versus 9.55° on 39 complete windows. The [V83 policy](docs/BOUND_LEARNING.md) changed one command compared with V79. [See both choices executed](docs/BOUND_CONTROL.md#checkpoint-interventions) and the [48 travel tests](docs/BOUND_CONTROL.md#physical-range-test).

## V77–V80 · Does a learned model change the push?

**[Watch Franka and rescore its decisions](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive)** · [Results](docs/DRIVE_RESULTS.md) · [Reproduce](docs/DRIVE_REPRODUCE.md) · [Standard Python review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v80-review.zip)

Franka has five pushes, including the probe, to finish within 10 mm of the goal. Neither neighbor can move more than 20 mm at any physics tick. On 108 new layouts V80 recorded **54 passes against 57 for V46**. It gained 13, lost 16 and reduced drift breaches from 24 to 17. It missed the 65–70% target. V46 remains the default after a separate 12-layout qualification.

| Test | What we measured |
|---|---|
| [V77 travel and reachability](docs/DRIVE_CONTROL.md) | On 232 eligible pushes, travel MAE fell from 13.81 to 8.00 mm. [48 extra physical trials](docs/DRIVE_CONTROL.md#physical-range-test) check the predicted maximum. |
| [V78 angular transfer and decay](docs/DRIVE_WORLD.md) | Across 28 complete four-step sequences the mean rotation error was **14.80°**, compared with V74 at 15.10°. The 95% interval for the difference includes zero. The target was below 10°. |
| [V79 long returns](docs/DRIVE_LEARNING.md) | A different fourth push brought 12 of 20 historical failures closer. Each branch passed once. Neither online update changed a first command in the fixed-pool test. |
| [V80 risk-aware MPC](docs/DRIVE_RESULTS.md) | P95 was **93.33 ms** across 469 planning calls and 100.52 ms for searches alone. One call lasted 4.04 s. This excludes sensing and robot motion. |

In **281 post-probe decisions**, removing travel scoring and learned pose correction together changed 34 first commands on the same candidate sets. Removing only pose correction changed 20. Reverting only V78 to V74 changed none. These counts show how the ranking responds. On 12 separate physical ablation layouts, the full policy passed 6, compared with 7 without the learned pose update, 6 without travel, 6 without V79 and 5 without the risk term.

**How much travel is safe?** In the extra range test, the model reduced maximum-distance error from 17.66 to 7.24 mm. Yet its longest predicted push exceeded the neighbor limit in 11 of 12 starts. In closed-loop trials it predicted that 39 of 40 unfinished placements were within reach. Franka recovered 13.

[![Franka executing a five-push placement in the West layout](reference/drive/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#drive)

[West 026 · V80 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#drive) · [East 005 · V46 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#drive) · [All six films and selection rules](docs/DRIVE_VIDEO.md)

Both examples use recorded-state replays selected by outcome. West 026 also had an abnormal V46 probe impulse. The films illustrate two failure modes. Use the paired data for the comparison.

## V73–V76 · A clear path can still leave Franka short

**[Explore 108 layouts and compare the next contact with RGB-D](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage)** · [Results](docs/STAGE_RESULTS.md) · [Reproduce](docs/STAGE_REPRODUCE.md) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v76-review.zip)

Franka gets five pushes to place a target within 10 mm of the goal. Neither neighbor may drift beyond 20 mm at any physics tick. On pushes three and four, the controller [works backward from a final approach](docs/STAGE_CONTROL.md), proposes intermediate target poses and tries small moves of either neighbor. Every new observation lets it reconsider the remaining sequence.

| Controller | Passes through push 4 | Final passes | Breaches | Early probe contacts | All calls P95 | Fifth search P95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 51 | 66/108 | 16 | 15 | 117.13 ms | 117.08 ms |
| V76 | 44 | 64/108 | 17 | 0 | 103.36 ms | 83.24 ms |

**V76 reached 59.26%.** It recovered 20 layouts on the final push, compared with 15 for V46. The policies reached different states. On the 32 layouts where both still needed a fifth push without an earlier breach, each recovered ten. V76 won ten of the 22 discordant pairs. The paired difference was −1.85 percentage points (95% interval −10.19 to +6.48). A separate 12-layout qualification kept V46 as the default.

[![Franka moving a neighbor in East 014](reference/stage/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#stage)

[**Watch East 014**](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#stage) to see a third-push neighbor move and an 8.00 mm finish. The paddle touched the red neighbor during descent, before the intended sweep. The early-contact column above covers only the opening probe. In [**High 008**](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#stage), all 35 sampled approaches are clear after the fourth push, yet even the closest feasible forecast misses the goal. These outcome-selected films use recorded poses. The [other four videos](docs/STAGE_VIDEO.md) use the original simulation camera.

**Where did the fifth push fail?** All 49 pending V76 layouts had a clear approach in RGB-D. Just 19 had a feasible forecast inside the goal. All [17 longitudinal misses](docs/STAGE_CONTROL.md#was-the-fifth-push-too-short) occurred on layouts without such a forecast. The 12-layout component test produced four passes with the full policy and the same four without the new backward search.

The [contact layer](docs/STAGE_WORLD.md) learns from paddle and floor impulses and transient angular momentum. On 45 four-command windows, mean planar error fell from 14.91 to 14.03 mm while 3D rotation error rose from 14.98° to 15.23°. The median rotation error was 8.20°. [Two return-based policy updates](docs/STAGE_LEARNING.md) improved overall return forecasts but changed only two of 314 decisions on fixed candidate sets.

The [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v76-review.zip) covers 216 paired executions and 60 additional ablation runs. Use `python v76-review.zip --csv pairs.csv` with standard Python 3.10+ or extract it to open the offline viewer.

## V69–V72 · A faster planner that misses more final pushes

**[Explore 108 matched layouts and 16 physical interventions](https://lhappycureall.github.io/physical-ai-simulation-lab/#cycle)** · [Full results](docs/CYCLE_RESULTS.md) · [Reproduce](docs/CYCLE_REPRODUCE.md) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v72-review.zip)

Can a Franka arm use a learned contact correction to anticipate the next four pushes? We trained a [recurrent model](docs/CYCLE_WORLD.md) through an unrolled planar friction solver around a frozen 6-DoF guide. [Real Isaac Sim action branches](docs/CYCLE_BRANCH.md) supplied new contacts and [paired rewards](docs/CYCLE_LEARNING.md). The [controller](docs/CYCLE_CONTROL.md) screens candidates on CUDA, checks contact sequences on CPU and replans from RGB-D observations.

| Same 108 layouts, four unseen shapes | Pass after ≤4 pushes | Joint pass | Early contact | Neighbor breach | All calls P95 |
|---|---:|---:|---:|---:|---:|
| V46 | 50 | **68/108** | 13 | 18 | 109.40 ms |
| V72 | 49 | 57/108 | **0** | **15** | **77.25 ms** |

**V72 passed 52.78%.** The target must finish within 10 mm while neither neighbor may exceed 20 mm of drift at any physics tick. Nine pairs changed to passes and 20 to failures. The last push recovered 8 layouts for V72 and 18 for V46. V46 remains the default after a separate qualification test. Timing spans all 488 V72 planner calls, including probes and stops. Two calls exceeded 100 ms. Camera acquisition and arm motion are excluded.

[![Two Franka continuations for the same West 014 layout](reference/cycle/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#cycle)

[High 000 camera](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=high#cycle) · [West 014 gain](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#cycle) · [West 000 loss](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#cycle) · [Video selection](docs/CYCLE_VIDEO.md)

**Four-step rotation fell short of the 10° goal.** On the 37 executions with four post-probe commands, mean SO(3) error rose from 11.67° to 12.31°. Median error was 7.64°. The [rollout audit](reference/cycle/rollout.json) uses a single initial observation and the actual command sequence. The [fifth-push study](docs/CYCLE_FINISH.md) tests how often a wider search can recover a predicted contact.

To recount 216 primary and 60 ablation runs, download the ZIP above and run `python v72-review.zip`. Extract it to open the offline trajectory viewer.

## V65–V68 · What should Franka leave for the last push?

**[Compare 108 layouts and replay 13 physical branches](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork)** · [Results and ablations](docs/FORK_RESULTS.md) · [Controller](docs/FORK_CONTROL.md) · [Reproduce](docs/FORK_REPRODUCE.md) · [Offline review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v68-review.zip)

Franka spends more computation on push four, testing how each action changes access to the target. On push five it reads the camera again and verifies a shorter list of contacts. The benchmark includes four new target shapes. A joint pass requires the target within 10 mm of its goal and each neighbor within 20 mm of its initial position throughout the trial.

| Controller | Passes after 4 | Final passes | Neighbor breaches | Early probe contacts | Fifth search p95 | All searches p95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 47 | 60/108 | 14 | 4 | 117.84 ms | 118.65 ms |
| V68 | 38 | 63/108 | 20 | 0 | **70.77 ms** | 109.39 ms |

**All 49 V68 fifth searches finished within 100 ms.** Joint success reached 58.33%, eight passes short of 65%. The paired gain of 2.78 percentage points has a 95% interval of −5.56 to +11.11. The search clock excludes sensing and robot motion. Qualification kept V46 active.

[![Franka executing the low-friction trial](reference/fork/low-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=low#fork)

[Original camera](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=low#fork) · [West 005 gain](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#fork) · [High 002 loss](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#fork) · [How we selected the films](docs/FORK_VIDEO.md)

The [13 physical interventions](docs/FORK_BRANCH.md) each replayed a failed fourth push and a different continuation. Neither arm rescued a layout. The [new angular model](docs/FORK_ROTATION.md) reduced mean one-step yaw error from 5.44° to 5.40° and increased four-step error from 13.40° to 14.20°. Two [continual learning updates](docs/FORK_LEARNING.md) passed the historical guard. On the test observations the updated network changed only one of 317 executed choices when the feasible candidates were held fixed.

## V61–V64 · Can a safer approach leave room to finish?

**[Play the films and inspect 108 matched layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/#clearance)** · [Results and ablations](docs/CLEARANCE_RESULTS.md) · [Controller](docs/CLEARANCE_CONTROL.md) · [Reproduce](docs/CLEARANCE_REPRODUCE.md) · [Offline review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v64-review.zip)

Franka used RGB-D to check the paddle's clearance, tested new contact angles with two pushes left and estimated each plan's chance of finishing. We tested four previously unseen target shapes across four tabletop conditions. Each controller got the same 108 initial layouts. A pass required at most 10 mm final target error and at most 20 mm of displacement for either neighbor throughout the trial.

| Controller | Early probe contacts | Passes by push 4 | Recovered on push 5 | Final passes | Breaches | Search p95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 6 | 49 | 15 | 64/108 | 19 | 121.33 ms |
| V64 | 0 | 54 | 10 | 64/108 | 18 | 93.33 ms |

**Both passed 59.26%.** V64 met the 100 ms search target and fell seven passes short of 65%. The fifth push alone took 109.37 ms at p95. Timing excludes sensing and arm motion. A [same-observation check](docs/CLEARANCE_CONTROL.md) found that wider search increased the number of feasible final plans from 156 to 215. Both searches predicted a hit on exactly the same 11 of 35 fifth-push states.

We replayed [16 failures](docs/CLEARANCE_BRANCH.md) with two continuations each and collected two further rounds of exploration. The [retention check](docs/CLEARANCE_LEARNING.md) rolled back both updates. The separate qualification trial kept V46 active. We also [let the rejected update drive Franka](docs/CLEARANCE_SHADOW.md) on the 12 ablation layouts. With the same finalists, removing only the terminal probability changed zero of 301 executed choices.

[![Franka in the High 000 trial](reference/clearance/high-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=high#clearance)

[Original camera](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=high#clearance) · [Replay where V64 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#clearance) · [Replay where V46 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#clearance) · [Film selection](docs/CLEARANCE_VIDEO.md) · [Probe stress test](docs/CLEARANCE_STRESS.md)

## V57–V60 · Which push is worth spending?

**[Watch six films and step through 108 paired layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget)** · [Results and ablations](docs/BUDGET_RESULTS.md) · [Reproduce](docs/BUDGET_REPRODUCE.md) · [Offline review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v60-review.zip)

We restored [12 failed trajectories](docs/BUDGET_BRANCH.md) in Isaac Sim and executed two continuations from each restart. A [value and policy network](docs/BUDGET_LEARNING.md) learned from measured returns and two rounds of Franka exploration. With observations and verified candidates held fixed, the two learned scores changed 25 of 294 post-probe commands. We tested four new target shapes on a tabletop with different friction and approach directions.

| Controller | Passes by push 4 | Recovered on push 5 | Final passes | Neighbor breaches | Search p95 |
|---|---:|---:|---:|---:|---:|
| V46 | 51 | 16 | 67/108 | 14 | 109.54 ms |
| V60 | 51 | 11 | 62/108 | 15 | 79.75 ms |

**V60 reached 57.41% and met the 100 ms planning target.** It fell nine passes short of 65%. Search excludes sensing and arm motion. V60 gained seven passes and lost twelve on matched layouts. The separate qualification test retained V46. In [20 of 35 last pushes](docs/BUDGET_CONTROL.md) V60 failed within the neighbor limit and no feasible finalist predicted a hit. The [first-contact audit](docs/BUDGET_PROBE.md) found early contact on eight pairs. All layouts remain in the result.

On eight separate ablation layouts the full controller passed four. Removing the budget term yielded six passes, removing the policy term or reverting to the seed model yielded five, and expanding the search yielded four with p95 of 116.24 ms. This small study does not establish a success benefit from the learned components.

[![V60 high-friction fourth push with camera, return estimate and measured drift](reference/budget/high-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget)

[Original captures and replay notes](docs/BUDGET_VIDEO.md) · [V60 wins · West 018](reference/budget/action-pair.mp4) · [V46 wins · High 007](reference/budget/regression-pair.mp4) · [Check the 256 executions](examples/v60-review.zip)

## V53–V56 · Can the fourth push set up the fifth?

**[Watch both outcomes and step through 108 paired layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/#terminal)** · [Results](docs/TERMINAL_RESULTS.md) · [Reproduce](docs/TERMINAL_REPRODUCE.md) · [Run the offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v56-review.zip)

Franka learned from two rounds of [active exploration](docs/TERMINAL_EXPLORE.md). A [contact classifier](docs/TERMINAL_ONSET.md) scores each proposed target push. The controller works backward from the goal and verifies two-push sequences against five material hypotheses. Two new scene families changed object footprints and target friction together. A [separate friction exchange](docs/TERMINAL_TRANSFER.md) holds each layout fixed.

| Policy | Passes by push 4 | Recovered on push 5 | Final passes | Peak drift breaches | Search p95 |
|---|---:|---:|---:|---:|---:|
| V46 | 43 | 20 | 63/108 | 12 | 108.36 ms |
| V56 | 43 | 15 | 58/108 | 15 | 112.48 ms |

**V56 met the timing budget and missed the 55% target by two layouts.** It gained six passes and lost eleven relative to V46. The [automatic gate](docs/TERMINAL_LEARNING.md) retained V46 before this test. The [ranking audit](docs/TERMINAL_CONTRIBUTION.md) identifies when contact scores changed the first command.

[![V56 fourth push, observed RGB-D frame and measured drift](reference/terminal/low-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/#terminal)

[Live camera · Low 000](reference/terminal/low-pair.mp4) · [Live camera · High 000](reference/terminal/high-pair.mp4) · [V56 wins · Low 013](reference/terminal/action-pair.mp4) · [V46 wins · High 012](reference/terminal/regression-pair.mp4) · [Film notes](docs/TERMINAL_VIDEO.md)

## V50–V52 · Does learning from contact improve a robot's next push?

**[Watch the comparison and inspect 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/#results)** · [V52 results](docs/CONTINUAL_RESULTS.md) · [Replay and rollback](docs/CONTINUAL_LEARNING.md) · [Exploration](docs/CONTINUAL_EXPLORE.md) · [Long rollouts](docs/CONTINUAL_LONG.md)

The learned world model changed 43 first commands on 37 layouts. V52 passed **46/108** versus **48/108** for V46. Neighbor breaches fell from 23 to 18. Search p95 was **116.41 ms**, within the 120 ms budget. The 55% joint success target remains open. V52 led by six placements after four pushes, then recovered only four more on the final push while V46 recovered twelve.

[![A replay of the recorded V46 and V52 trajectories on Low 018](reference/continual/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/#results)

[Recorded-state replay · Low 018](docs/CONTINUAL_VIDEO.md) · [Original low-friction trial](reference/continual/low-pair.mp4) · [Original high-friction trial](reference/continual/high-pair.mp4)

[Download the offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v52-review.zip) and run `python v52-review.zip` with Python 3.10+. It checks score tables from 248 Isaac Sim trials. Extract the ZIP to open the stroke viewer. [Reproduce the study](docs/CONTINUAL_REPRODUCE.md) for the raw sensor audit and fresh simulation commands.

## Learn the methods in seven labs

**[Download labs.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/tutorials/labs.zip)** and run the command below in your downloads folder. Python 3.10+ is enough. You can skip the full repository download. Expect `PASS  7/7 labs`.

```sh
python labs.zip
```

Start with [mass and friction](tutorials/01-identification.md), [RGB-D reconstruction](tutorials/02-rgbd.md) and [rotation drift](tutorials/03-rotation.md). Compare preconditioners in [Newton–Krylov contact](tutorials/04-newton-krylov.md), check [implicit gradients](tutorials/05-adjoint.md), then [replan a push](tutorials/06-mpc.md) and [audit paired trials](tutorials/07-paired-trials.md). The [course guide](tutorials/README.md) maps the simplified exercises and recorded data to V1–V48.

## Reproduce a result with Python

**[Download the Franka starter](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip)** · [Walkthrough](examples/franka/README.md) · [Franka video](reference/return/high-pair.mp4)

Download the 1.6 MB ZIP above and run this command from the download folder. It uses the Python standard library. The package includes measured XY positions at 240 Hz and original search timings for 208 Isaac Sim trials.

```sh
python franka-starter.zip
```

Expect **V46 46/104** and **V48 33/104**. Unzip it and open `inspect.html` to step through any pair. Start with Low 000. Why did the robot miss the joint criterion after reaching its goal? Run `python franka-starter.zip --drift-mm 21` to see what changes when the limit moves by 1 mm.

For a first contribution, [report a reproduction](https://github.com/LHappyCureall/physical-ai-simulation-lab/issues) with your Python version, command, result and any layout where the outcome surprised you. The [full study](docs/RETURN.md) includes policy replay and fresh simulation instructions.

## V49 · Can a robot choose what to learn?

[Autonomous exploration](docs/SELF_LEARNING.md) · [Ordinary-action control](docs/ACQUISITION.md) · [Roadmap](docs/ROADMAP.md) · [Paired scores](reference/discovery/passive/comparison.json)

Franka chose a different push in 15 of 32 opportunities. It used 40 RGB-D observations to update its model, then froze the weights. An additional 16 runs used ordinary V46 actions to collect training data on the same layouts. Across both collections and the shared test we recorded **44 Isaac Sim episodes on 28 distinct layouts**.

On 35 target pushes in 12 held-out layouts, the active model reduced mean position error from 3.94 to 3.81 mm against V46. Mean rotation error rose from 6.26° to 6.36°. Both intervals include zero. V46 still chooses the test actions. The next question is when a learned correction can improve control without disturbing more neighboring objects.

## V47–V48 · Faster planning, fewer successful placements

[Franka results](docs/RETURN.md) · [V47 training](docs/RETURN_LEARNING.md) · [Physical alternatives](docs/RETURN_FORKS.md) · [Rotation memory](docs/RETURN_LONG.md) · [Scoring protocol](docs/RETURN_PROTOCOL.md)

Planning backward from the goal reduced search p95 from 114.36 to **103.36 ms** on the same 104 new layouts. Joint success dropped from 44.2% to **31.7%**, below the 55% target. V48 was closer along the goal axis after three pushes but finished more than 10 mm short on 47 layouts, compared with 36 for V46. The late approach is the main unresolved problem.

[![Isaac Sim overhead and studio recordings with predicted and measured trajectories during obstacle clearance](reference/return/high-pair.png)](reference/return/high-pair.mp4)

[High friction · Successful obstacle move](reference/return/high-pair.mp4) · [Low friction · A 0.20 mm breach](reference/return/low-pair.mp4) · [All matched trials](reference/return/inspect.html)

## V45–V46 · Can Franka leave room for the last push?

[Paired study](docs/PASSAGE.md) · [Failure-based training](docs/PASSAGE_LEARNING.md) · [84-second rotation tests](docs/PASSAGE_LONG.md) · [Protocol](docs/PASSAGE_PROTOCOL.md) · [Offline replay](reference/passage/inspect.html)

**V46 passed 47 of 104 layouts (45.2%).** V38 passed 48 on the same resets. Planning p95 dropped from 171.83 to **136.87 ms**. Fewer neighbors crossed the 20 mm limit (35 → 18 trials), but the target finished more than 10 mm short more often (15 → 26). The 50% success target remains open.

[![Isaac Sim recording with measured and forecast positions, a synchronized overhead view and matched V38 trace](reference/passage/low-pair.png)](reference/passage/low-pair.mp4)

**Watch the first trial in each group** · [Low friction, successful detour](reference/passage/low-pair.mp4) · [High friction, obstacle move and failed placement](reference/passage/high-pair.mp4)

Franka checks up to four pushes ahead, reuses shared contact calculations and replans from RGB-D. On 29 of the 34 trials that used all five pushes and missed only the goal, none of the final reviewed feasible commands predicted a hit. [Inspect those predictions](reference/passage/scores/terminal.json) and compare the alternative searches with the executed trajectories.

## V43–V44 · Predicting whether a push leaves room to finish

[V43 training](docs/STEER_LEARNING.md) · [Weights](reference/steer/learning/weights.npz) · [V44 experiment](docs/STEER.md) · [48 Franka runs](reference/steer/pilot/) · [Scores](reference/steer/scores/pilot.json) · [Camera replay](docs/STEER_LONG.md)

V43 learned from 1,305 intermediate states. Adding pose and clearance features reduced Brier loss from 0.2182 to 0.1294 on held-out historical layouts. The V44 pilot tested four controllers on 12 new layouts. V42 and V44 each passed 4/12. The camera study used another 24 recorded worlds.

## V41–V42 · Learning from failed pushes

[Franka results](docs/REFINE.md) · [Replay training](docs/REFINE_LEARNING.md) · [84-second rotation tests](docs/REFINE_LONG.md) · [Evaluation protocol](docs/REFINE_PROTOCOL.md)

**A better one-step forecast still left Franka short of the goal.** On 411 identical commands, the learned correction reduced position error from 3.67 to 3.34 mm. In closed loop V42 passed **36/104** matched layouts, compared with **43/104** for V38. Neighbor violations fell from 34 to 16. Search p95 reached **143.48 ms** on this machine. The 50% joint success target remains open.

[![V42 high-friction trial with Isaac Sim video, synchronized RGB-D, live errors and the V38 comparison](reference/refine/high-pair.png)](reference/refine/high-pair.mp4)

**Watch the first pair from each group** · [High friction, 4.14 mm final error](reference/refine/high-pair.mp4) · [Low friction, 8.33 mm final error](reference/refine/low-pair.mp4)

Both recordings show a successful final correction. Across 47 attempts that used all five pushes and missed only the goal, the planner predicted 42 of the misses before the last push. The next question is how to keep a feasible approach available earlier in the sequence.

## V39–V40 · Can Franka finish a push without disturbing its neighbors?

[Closed-loop study](docs/HORIZON.md) · [Learning from execution](docs/HORIZON_LEARNING.md) · [Long-horizon rotation](docs/HORIZON_LONG.md) · [Scores](reference/horizon/scores/)

Franka uses RGB-D after each push, searches up to four moves ahead and checks how far both neighbors move throughout each predicted stroke. The controller passed **38 of 108 new layouts**. All 362 searches finished within 200 ms on the test machine, with a 109.68 ms p95. On the 12 layouts shared with V38, V40 reduced displacement violations from five to three but also cut joint successes from six to four.

[![Isaac Sim capture of Franka moving a neighbor to clear the target, with measured displacement and planner telemetry](reference/horizon/demo.png)](reference/horizon/make-room.mp4)

**Watch the two scored runs** · [Making room, 4.02 mm final error](reference/horizon/make-room.mp4) · [Detour, 13.82 mm final error](reference/horizon/detour.mp4)

## V37–V38 · Making room before the next push

[Franka experiment](docs/SEQUENCE.md) · [Offline reachability](docs/SEQUENCE_OFFLINE.md) · [84 s prediction tests](docs/SEQUENCE_LONG.md) · [Download interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/sequence/replay.html)

**Can moving an obstacle help without pushing it too far?** Franka may move the nearest neighbor once, take a detour or push directly. After each stroke it measures all three pieces with RGB-D and replans. In 24 paired three-push layouts the new controller passed **9/24**, compared with **7/24** for V36. Both hit the target 11 times. The new controller reduced neighbor violations from 10 to seven. The paired difference in success remains uncertain.

[![Franka making room for the target, with a synchronized top view and displacement limits](reference/sequence/franka.png)](reference/sequence/make-room.mp4)

[Move the obstacle · filmed replay](reference/sequence/make-room.mp4) · [A detour that failed](reference/sequence/detour.mp4) · [Five-push closed loop](reference/sequence/five-push.mp4)

A separate five-push experiment passed **7/12** with obstacle access and **3/12** with target-only contacts. Checking drift at every physics tick reduces the first count to 6/12. All 94 V38 Sequence searches stayed within 200 ms, with p95 **119.92 ms**. The [full results](reference/sequence/scores/) retain all 96 Isaac Sim executions. In a separate long-horizon test, fixed averaging beat the recurrent fusion model on the eight new worlds.

## V35–V36 · Reachable contacts and offline reinforcement learning

[Experiment and reproduction](docs/REACH.md) · [Planner](reach_lab/planner.py) · [Double Q training](reach_lab/learn.py) · [Franka video](reference/reach/franka.mp4) · [Lateral pushes](reference/reach/lateral.mp4) · [Scores](reference/reach/scores/) · [Download interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/reach/replay.html)

**Can Franka place a target within 10 mm while keeping both neighbors within 20 mm of reset?** V35 checks where the paddle can make first contact and simulates alternate approaches. V36 learns action values and displacement risk from previous executions and simulated branches. Across 24 paired layouts V36 passed 3 and V34 passed 1. The difference remains uncertain. The strongest primary result was V35 without the learned ranking terms, with 2 successes in 12 trials.

[![Franka contact decisions and joint outcomes](reference/reach/franka.png)](docs/REACH.md#primary-comparison)

Across 108 Isaac Sim episodes, **214/214 searches took less than 200 ms**, including contact verification. The maximum was 100.95 ms. A separate [rotated task](docs/REACH.md#rotated-layouts) recorded 13 side pushes and two reverse pushes by V36. Mean placement error fell from 101.29 to 12.53 mm, but only two layouts met both limits. The replay lets you inspect the commanded pushes, forecast centers and measured drift on every layout.

## V33–V34 · Multi-fidelity prediction and closed-loop Franka MPC

[Experiment and reproduction](docs/FIDELITY.md) · [Training](fidelity_lab/train.py) · [Planner](fidelity_lab/planner.py) · [6-DOF solver](fidelity_lab/contact.cpp) · [Franka video](reference/fidelity/franka.mp4) · [Scores](reference/fidelity/scores/) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/fidelity/replay.html)

**All 192 post-probe searches finished within 200 ms** across 96 simulated Franka executions. In the main experiment, the full controller screened 32 action queues on CUDA and verified six with parallel CPU contact solves. Median search time was 33.44 ms. On the same 24 executed pushes, maximum neighbor displacement MAE fell from 8.19 to 2.37 mm. Only **1/12** layouts met both placement and neighbor limits. [Two independent follow-ups](docs/FIDELITY.md#independent-follow-ups) show why a wider shortlist and terminal corrections still missed the joint goal.

[![V34 Franka execution and measurements](reference/fidelity/franka.png)](docs/FIDELITY.md#paired-closed-loop-test)

V33 doubled the training gradient window to 400 ms. Rotation gains reversed in the second 84 s cohort. On separate five-body camera trials, 5 Hz RGB-D updates with online correction achieved 1.33 mm and 1.46° mean error. [Compare open-loop forecasts, visual feedback and ablations](docs/FIDELITY.md#v33-training-and-long-horizon-evaluation).

## V31–V32 · Contact events and fast GPU multiple shooting

[Experiment and reproduction](docs/SHOOTING.md) · [Spin correction](shooting_lab/train.py) · [Parallel solver](shooting_lab/shoot.py) · [Franka video](reference/shooting/franka.mp4) · [Scores](reference/shooting/scores/) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/shooting/replay.html)

**All 48 searches by the full V32 policy finished within 200 ms** across two Isaac Sim experiments. Its median was 9.57 ms in the primary test and 9.81 ms on fresh layouts. The speed comes from differentiating a learned planar push model. On identical executed commands, maximum neighbor displacement error rose from 4.05 mm for V31's 6-DOF solver to 14.29 mm for the fast model. In the primary test V32 met both placement and neighbor limits in just 1/12 layouts. [See the 60 primary executions and 36 follow-up trials](docs/SHOOTING.md#primary-closed-loop-experiment).

[![V32 Franka pushes and per-layout results](reference/shooting/franka.png)](docs/SHOOTING.md#primary-closed-loop-experiment)

V31 adds an angular impulse correction and weights repeated impacts during training. Its spin head reduced mean rotation error by 6.63° in the first 84 s test but only 0.52° in replication. The independent 5 Hz camera experiment reached 1.55° after the second impact. [Compare the three open-loop cohorts, ablations and visual intervals](docs/SHOOTING.md#independent-open-loop).

## V29–V30 · GPU planning and differentiable Franka pushes

[Results and reproduction](docs/ADJOINT.md) · [CUDA contact adjoint](adjoint_lab/gpu.py) · [Planner](adjoint_lab/planner.py) · [Franka video](reference/adjoint/franka.mp4) · [Scores](reference/adjoint/scores/) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/adjoint/replay.html)

Across 12 matched Isaac Sim layouts, GPU Joint cut median search time from **4.70 s to 0.79 s**. It completed 17 of 24 searches within one second. Differentiating the implicit solver improved the predicted cost in 21 of 23 searches, yet the refined controller took 2.48 s per search at the median and tied GPU Joint at **3/12** successes. Both target accuracy and neighbor motion count.

[![Franka pushes and task outcomes in 48 trials](reference/adjoint/franka.png)](docs/ADJOINT.md#franka-results)

V29 trains on changes in motion at four time scales, including angular impulse and an energy penalty. On two independent 84 s cohorts, averaging V27 and V29 reduced mean position error by 11.33 and 10.67 mm versus V27. Long-run rotation still drifted. In eight shorter scenes, 5 Hz RGB-D feedback brought rotation error after the second impact to **3.02°**. [Compare the open-loop and camera results](docs/ADJOINT.md#long-open-loop).

## V27–V28 · Franka plans with an implicit contact solver

[Report and reproduction](docs/COUPLED.md) · [Block Newton–PCG](coupled_lab/solver.py) · [Joint MPC](coupled_lab/planner.py) · [Franka video](reference/coupled/franka.mp4) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/coupled/replay.html) · [Eight evaluations](reference/coupled/scores/)

After a shared probe, Franka simulates candidate pushes with a learned 6-DOF contact model and plans how far to move neighboring pieces. In 12 matched layouts the joint controller eliminated 11 early stops compared with the conservative V26 screen. It met both the 10 mm placement and 20 mm neighbor-motion limits in **2/12**, tying V26 Risk. Median planning time was 6.84 s.

[![Predicted poses, executed Franka pushes and measured drift in 48 trials](reference/coupled/franka.png)](docs/COUPLED.md#franka-closed-loop)

At 96 matched impacts, adaptive block Newton–PCG reduced the number of relative residuals above 1% from **45 to 7** compared with scalar preconditioning. Mean angular error at 200 ms improved, but the V27 model regressed over 84 seconds. [See both independent 84 s cohorts, the loss ablation and the RGB-D comparison](docs/COUPLED.md#ablations).

## V25–V26 · Implicit contact forecasts and risk-constrained Franka control

[Study and reproduction](docs/IMPLICIT.md) · [Implicit Newton–PCG](implicit_lab/solver.py) · [Risk-constrained MPC](implicit_lab/planner.py) · [Scores](reference/implicit/scores/) · [Franka video](reference/implicit/franka.mp4) · [Guarded trial](reference/implicit/guard.mp4) · [Download interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/implicit/replay.html)

After 7,200 optimizer updates across three training runs, the adaptive implicit solver reduced 200 ms rotation error from **23.48° to 19.16°** against V23. On 16 eight-body scenes over 72 seconds, the hybrid ensemble improved on V24 by **1.86°**. The final six seconds still averaged 114.31°. With 5 Hz RGB-D on eight five-body scenes, directly restarting V25 reduced rotation error after the second impact to **4.17°**.

[![Measured impact error, 72-second drift, vision feedback and uncertainty coverage](reference/implicit/summary.png)](docs/IMPLICIT.md)

We also ran [84 simulated Franka trials](docs/IMPLICIT.md#franka). The online controller used a frozen graph model with 49 material hypotheses. It underestimated neighbor motion and worsened final placement. A shorter-stroke intervention avoided all 12 breaches on fresh layouts, but stopped early nine times and missed every goal. The study separates motion limits from task completion and includes the failed executions.

## V23–V24 · What happens when solved impulses drive the next prediction?

[Study and reproduction](docs/RECURSIVE.md) · [Differentiable solver](recursive_lab/engine.py) · [Franka video](reference/recursive/franka.mp4) · [Download interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/recursive/replay.html) · [Weights](reference/recursive/model/) · [Scores](reference/recursive/scores/) · [中文](docs/README.zh-CN.md)

At 60 Hz, the world model carries pose, linear velocity and spatial angular momentum through a learned multipoint contact solver. In 95 windows starting just before a collision, 200 ms rotation error fell from **35.12°** with single-point contact to **26.35°** with multiple points and **22.25°** with learned contact corrections. Over 60 seconds, the same recursive model drifted more than V21.

[![Local contact windows, long-horizon drift and camera feedback](reference/recursive/dynamics.png)](docs/RECURSIVE.md)

In 20 fresh eight-body worlds, combining both forecasts with a decay time chosen on validation data reduced mean open-loop angular error from **91.04° to 88.63°** relative to V21. [Inspect the geometry cost](docs/RECURSIVE.md#long-horizon-follow-ups). On a separate five-body test, 5 Hz RGB-D brought second-impact error to **2.83°**. On 12 matched Franka layouts, better one-push forecasts still led to worse final placement. [See all 48 robot trials](docs/RECURSIVE.md#franka).

## V21–V22 · Does a tighter contact solve prevent rotation drift?

[Study and reproduction](docs/SPATIAL.md) · [6-DOF impulse solver](spatial_lab/contact.py) · [Franka video](reference/spatial/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/spatial/replay.html) · [Weights](reference/spatial/model/) · [Scores](reference/spatial/scores/) · [中文](docs/README.zh-CN.md)

We trained an object-centric graph GRU through a differentiable Newton–Krylov contact solve with angular impulses, compound inertia and Coulomb friction. On 20 eight-body scenes over 48 seconds, increasing the Newton budget from two to eight steps cut the contact residual **45-fold**. Rotation error stayed near **96°**. Replaying the same forces in PhysX with probe-estimated properties still gave **82.96°** mean error.

[![Contact convergence, 48-second open-loop forecasts and second-impact RGB-D results](reference/spatial/dynamics.png)](docs/SPATIAL.md)

In eight separate five-body scenes, 5 Hz RGB-D and a short angular momentum prior reduced second-impact rotation error from **79.49° to 2.94°**. Across 48 simulated Franka runs, adding a turn penalty brought mean goal error to **8.93 mm**. The same weights with impulses disabled reached **8.63 mm**. [See every layout and two failures](docs/SPATIAL.md#franka-closed-loop-results).

## V19–V20 · Can a contact solver improve a world model?

[Study and reproduction](docs/CONSTRAINED.md) · [Newton–PCG kernel](constrained_lab/contact.py) · [Franka video](reference/constrained/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/constrained/replay.html) · [Weights](reference/constrained/model/) · [Scores](reference/constrained/scores/) · [中文](docs/README.zh-CN.md)

We trained a three-hypothesis graph GRU through a batched, differentiable contact solve. At three Krylov iterations, Jacobi preconditioning reduced the median relative residual from **0.0640 to 0.0335** on 162 coupled systems. Final projection removed table crossings deeper than 5 mm. A separate geometric pass reduced deep body-pair overlaps from **7,622 to 4** across 241,920 pair-frames in the 36-second test, adding 0.17 mm to mean position error.

[![Krylov residuals and penetration counts for three test populations](reference/constrained/numerics.png)](docs/CONSTRAINED.md)

Across 48 simulated Franka executions, the controller that updated mass and friction estimates and checked its queued action averaged **7.62 mm** final error. The V18 controller averaged **9.67 mm** on the same 12 layouts. The paired interval still includes zero. [Inspect every layout and the regression on H05](docs/CONSTRAINED.md#paired-results).

## V17–V18 · Can one probe improve a robot's next push?

[Study and reproduction](docs/OBJECT.md) · [Franka video](reference/objects/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/objects/replay.html) · [Protocol](docs/OBJECT_PROTOCOL.md) · [Weights](reference/objects/model/) · [Recorded trials](reference/objects/robot/) · [Scores](reference/objects/scores/)

One object-centric graph GRU predicts rigid poses, contacts and position uncertainty from a probe and a proposed action. Trained on two to four bodies, it reduced mean position error from **114.48 to 92.83 mm** over 24 seconds on eight bodies compared with ignoring the probe. Rotation still drifted by 84.77° on average. In a separate five-body test, combining 5 Hz RGB-D with short spin extrapolation brought second-impact rotation error to **3.40°**. [Explore why a floor constraint increased position error](docs/OBJECT.md#physical-feasibility-check).

On 12 matched Franka layouts, a fixed probe reduced mass estimation error from **55.1 to 22.9 g**. None of the four controllers established a reliable gain in final accuracy. [See the largest risk-aware regression](docs/OBJECT.md#anatomy-of-a-regression).

[![Actual RGB-D decision frames and paired results for 48 simulated Franka trials](reference/objects/franka.png)](docs/OBJECT.md)

## V16 · When should the robot keep its plan?

[Franka video](reference/unified/franka.mp4) · [Download the 3D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/unified/replay.html) · [Study and reproduction](docs/UNIFIED.md) · [Frozen protocol](docs/UNIFIED_PROTOCOL.md) · [Shared weights](reference/unified/model/) · [中文](docs/README.zh-CN.md)

One recurrent model predicts three tumbling bodies and evaluates candidate pushes for a simulated Franka. A single RGB-D scan reconstructs the unfamiliar footprints from solid-color pieces. On twelve paired layouts, asking whether a new plan would survive small pose errors reduced regressions larger than 5 mm from **four to two** compared with always replanning. The worst loss grew to 10.78 mm. [See when the guard failed](docs/UNIFIED.md#robot-decisions).

[![Three Franka planning policies and matched 12- and 24-second forecasts on unseen shapes](reference/unified/results.png)](docs/UNIFIED.md)

During the second impact window in eight 24-second trials, increasing markerless updates from 1 Hz to 5 Hz cut mean angular error from **49.78° to 22.52°**. Holding the latest angle was still a strong baseline. A [separate eight-trial follow-up](docs/UNIFIED.md#a-follow-up-on-rotation) tested whether measured angular velocity could do better.

## V15 · Can a Franka correct its next push?

[Franka video](reference/pose/franka.mp4) · [Download the 3D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/pose/replay.html) · [Results and reproduction](docs/POSE.md) · [Frozen protocol](docs/POSE_PROTOCOL.md) · [Weights](reference/pose/models/) · [中文](docs/README.zh-CN.md)

The simulated Franka looks down at three irregular pieces, predicts the effect of candidate strokes and pushes the yellow L toward a target. Replanning from RGB-D after each stroke cut mean final error from **15.18 to 8.98 mm** across twelve paired layouts. It helped in seven and hurt in five. [Inspect a successful correction and a regression](docs/POSE.md#from-a-depth-image-to-the-next-push).

[![Franka pushing an L, all twelve paired results and SE(3) forecasts with visual feedback](reference/pose/results.png)](docs/POSE.md)

In a separate experiment, the same shapes tumble and collide in 3D. Over eight 24-second runs, a six-second model averaged **113.64 mm and 103.21°** of error in open loop. One tagged RGB-D update per second brought that to **24.90 mm and 17.52°**. The arm uses a separate stroke predictor and solid-color pieces. [Explore the limits after repeated impacts](docs/POSE.md#what-survives-for-24-seconds).

## V14 · One sphere, two simultaneous contacts

[Franka video](reference/graph/franka.mp4) · [Download the offline player](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/graph/replay.html) · [Study and reproduction](docs/GRAPH.md) · [Frozen protocol](docs/GRAPH_PROTOCOL.md) · [Model weights](reference/graph/models/) · [中文](docs/README.zh-CN.md)

What happens when two collisions change the velocity of the same object in the same physics step? We trained a graph neural network to refine a joint contact solver, then trained a second network on 12-second forecasts. On 96 six-sphere trials, the mean error over the second following the first shared contact fell from **136.75 mm** with V13's independent responses to **5.39 mm** with a joint solve and **5.19 mm** with the graph correction.

[![Franka launching a sphere in Isaac Sim, six-sphere drift and the first second after shared contact](reference/graph/results.png)](docs/GRAPH.md)

The largest short-term improvement came from solving simultaneous contacts together. The network's additional effect over 12 seconds was inconclusive. In a separate simulated Franka stroke, a calibrated RGB-D camera refreshed the predicted state at 10 Hz. Mean error fell from 53.75 to 0.38 mm over 5.93 seconds. The arm followed a fixed stroke after aiming. [Explore the recordings and scores](docs/GRAPH.md#what-the-camera-changed).

## V13 · When collisions cascade

[Download the offline replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/impact/replay.html) · [Results and reproduction](docs/IMPACT.md) · [Frozen protocol](docs/IMPACT_PROTOCOL.md) · [Weights](reference/impact/models/) · [Isaac Sim recordings](reference/impact/data/) · [中文](docs/README.zh-CN.md)

**How much does the timing of a push matter?** We recorded 10-second interactions at 120 Hz in Isaac Sim. A contact network learned to predict both the velocity after a collision and the distance covered during it. On 128 held-out four-sphere trials with 25 ms force reversals, keeping each command reduced mean position error from **292.83 mm to 94.77 mm** compared with averaging commands every 100 ms. Both inputs delivered the same impulse in each block.

[![Ten-second errors and outcomes after collisions and force reversals](reference/impact/results.png)](docs/IMPACT.md)

Combining nine forecasts and correcting overlap brought that error to **86.10 mm**. By the final instant it had grown to **231.59 mm**. With noisy state updates once a second, a separate run of the single model averaged **3.93 mm**. Open the replay at **rapid-127** to inspect how three nearby spheres send the forecast off course in the first 75 ms. V13 uses known initial states, material IDs and prescribed forces in a frictionless plane.

## V12 · One pull, eight futures

[Download the offline viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/joint/index.html) · [Study and reproduction](docs/JOINT.md) · [Frozen protocol](docs/JOINT_PROTOCOL.md) · [Weights and training curves](reference/joint/models/) · [中文](docs/README.zh-CN.md)

After a 200 ms pull, which force sequence will bring a sliding or hinged panel closest to a target? We trained a recurrent network and a model that learns to weight 15 physical hypotheses. Each forecasts eight possible continuations for two seconds from the same five observations. PhysX then tells us how well each choice worked.

[![V12 forecast errors on 96 new panels and a failed decision after a rapid force reversal](reference/joint/results.png)](docs/JOINT.md)

On **96 held-out panels**, the structured model averaged **12.62 mm** marker error over 768 trajectories. A joint fit of mass and damping reached 14.11 mm and the direct GRU reached 17.38 mm. The chosen plan finished within 5 mm of the best candidate's target error in 79/96 cases. With more frequent, stronger force reversals that count fell to 36/96. See [the largest error](docs/JOINT.md#where-the-model-fails) or open Reversals, World 004 in the viewer.

## V11 · Can a short pull reveal a hidden joint and mass?

[Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/motion/index.html) · [120 USD panels](reference/motion/test/panels.zip) · [Study and reproduction](docs/MOTION.md) · [Protocol](docs/MOTION_PROTOCOL.md) · [Scores](reference/motion/test/score.json)

Three panels look the same when closed. One slides, one pivots on the left and one pivots on the right. We captured five RGB-D frames during a 200 ms pull, fitted each mechanism and reopened the resulting USDs in Isaac Sim. A second force sequence tested whether they moved like the originals.

[![Three matched panels and their PhysX responses to a new force](reference/motion/group.png)](docs/MOTION.md)

The estimator recovered the joint and side on **24/24 held-out panels**. Fitting the moving mass reduced mean marker trajectory error from **19.58 to 0.73 mm** compared with the same fitted joint at a fixed 1.1 kg. When we added a shared depth offset to each frame with 2 mm standard deviation, the joint labels stayed correct but only **16/24** panels stayed within 5 mm. The experiment uses known colour tags, a calibrated camera, direct forces and frictionless guides.

## V9–V10 · Can a reconstruction pass a physical test?

[Offline 3D viewer](reference/scene/index.html) · [12 USD scenes](reference/scene/meshes.zip) · [Isaac Sim video](reference/scene/probes.mp4) · [Results and submission guide](docs/SCENES.md) · [Evaluation protocol](docs/SCENE_PROTOCOL.md)

We captured 16 randomized workstations in Isaac Sim. Four were used for development. We [froze the algorithms and thresholds](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/e4766ad) before capturing the other twelve. Each test scene contains four familiar mechanisms or objects and two shapes from families absent in development. Reconstruction uses calibrated depth with no category or template input.

| Test across 12 new layouts | One oblique camera | Seven cameras |
|---|---:|---:|
| Full-scene volume IoU | 0.184 | **0.459** |
| Volume IoU in regions with unseen shape families | 0.267 | **0.889** |
| Silhouette IoU from two withheld views | 0.615 | **0.974** |
| Ball retained at the expected height on the raw triangle mesh | 1/12 | **12/12** |

[![An actual cabinet cross-section reveals false occupied space inside the closed cabinet](reference/scene/reconstruction.png)](docs/SCENES.md)

The volume score improved on every test scene, yet the reconstruction fills much of the space behind a closed cabinet door. The raw-mesh drop test uses the known container location and keeps the entire reconstructed scene as the collider.

### Four paired tests for hidden faults

[![Paired drawer, door, bin and tool trials at 1.67 seconds](reference/scene/probes.jpg)](reference/scene/probes.mp4)

For this separate experiment, the evaluator supplies the mechanism type and builds an isolated fixture from measured dimensions. All **48 nominal fixtures passed**. All **48 faulty twins failed** with the same control commands. The test detects four specific faults. Joint types and contact structure are provided by the fixture code.

Download the HTML and open it locally. The viewer includes all twelve test scenes. For a new algorithm, use the [submission interface](scene_lab/challenge.py) to separate the seven input views from the withheld cameras and label files. These are independent metrics inspired by [3DSceneBench](https://github.com/PranaLabs/3DSceneBench).

## V8 · Can a reconstructed crate hold a ball?

Two calibrated views of a workshop bay give us a shelf, a crate and a table. We fit three known templates using depth, export the assembly to USD, then drop a ball and push the crate in Isaac Sim. In a control run we fill the same crate with an invisible collider.

[![RGB-D inputs, held-out view and ball height with and without a hidden collider](reference/bay/study.png)](docs/WORKSHOP.md)

Both versions have **0.9979 foreground IoU** against the reference from the withheld view. Only the hollow one catches and retains the ball. The reconstruction achieves **0.42 mm** mean absolute size error over nine dimensions in this single synthetic, axis-aligned setup. We use our own measures. No official 3DSceneBench score has been computed.

[Reconstruction experiment](docs/WORKSHOP.md) · [USD and paired traces](reference/bay/) · [Depth fitter](asset_lab/recover.py) · [与 3DSceneBench 的区别](docs/README.zh-CN.md)

## V7 · Three moving objects in Isaac Sim

| [01 / Canopy](reference/assets/canopy/demo.mp4) | [02 / Turntable](reference/assets/player/demo.mp4) | [03 / Pepper plant](reference/assets/pepper/demo.mp4) |
|:---:|:---:|:---:|
| [![Probe lifting cloth](reference/assets/canopy/still.jpg)](reference/assets/canopy/demo.mp4) | [![Three physical joints](reference/assets/player/still.jpg)](reference/assets/player/demo.mp4) | [![Sliding pepper planter](reference/assets/pepper/still.jpg)](reference/assets/pepper/demo.mp4) |
| 345.83 mm of cloth lift | 33.33 rpm peak speed | 142.45 mm of travel |

**[Download the offline 3D viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/assets/index.html)** · [Experiments and failure analysis](docs/ASSETS.md) · [Parametric USD and URDF editor](docs/CATALOG.md)

Save the HTML file locally, then open it in a browser. Inspect the collision geometry, switch to the RTX recording and scrub the measured motion. Each scene is an original study based on a [Prana Labs example](https://pranalab.ai/examples). The turntable and pot use PhysX. Cloth and plant bending use separate numerical models running inside Isaac Sim.

## V5–V6 · Predicting the next collision from RGB-D

[Franka video · 11.5 s](reference/visual/franka/demo.mp4) · [Collision replay](reference/visual/replay.html) · [Study and reproduction](docs/VISUAL.md) · [中文说明](docs/README.zh-CN.md)

[![Franka starting a chain of impacts between four sliders in Isaac Sim](reference/visual/franka/demo.png)](reference/visual/franka/demo.mp4)

A camera tracks a rectangle, a square and two discs on a planar air table. Four models trained for a combined **146,000 updates** across dynamics, visual motion estimation, multi-step prediction and material identification. We froze the forecast methods before generating a fresh set of 128 scenes. Of these, 114 had a chain of impacts.

| Mean centre error after a chain | Baseline | Improved prediction |
|---|---:|---:|
| Four initial RGB-D frames, then up to 3.9 s without updates | Single-step model 123.03 mm | 16-trajectory median 109.95 mm |
| New RGB-D every 100 ms, scored before each correction | Damped free flight 1.86 mm | Learned contacts with known materials 1.04 mm |

The 10 Hz results cover one to three frames ahead. Long forecasts still drift. The median helped on average but lost to the single-step model on the one recorded Franka launch. The motion classifier identified 80.47% of materials in the fresh set and only one of four on that launch.

[Comparison plot](reference/visual/results.png) · [Frozen model evaluation](reference/visual/confirm/comparison.json) · [Model code](visual_lab/)

## V2–V3 · Closing the loop through contact

[Franka video · 10 s](reference/franka/demo.mp4) · [Contact inspector](reference/franka/inspect.html) · [Multi-object replay](reference/world/replay.html) · [中文说明](docs/README.zh-CN.md)

[![Franka Panda pushing a slider in Isaac Sim with overhead RGB-D, identification and measured contact force](reference/franka/demo.png)](reference/franka/demo.mp4)

A Franka Panda locates a slider, probes it with a paddle, estimates mass and sliding friction, then chooses up to two more pushes. On **12 new test sliders**, the adaptive controller reached the target **12 times**, compared with **4** for a fixed-parameter controller. Both used the same visual feedback, probe and action budget. The video shows a separate demonstration recorded in Isaac Sim.

### Control experiment

The camera sees colour and depth. A PhysX sensor measures the normal force between the hand and slider. The agent fits a friction model to motion and impulse. A response model learned from 168 calibration strokes selects a speed. The arm follows joint targets. The object stays where it lands after every push.

The goal is 140 mm forward. Success requires X error within 12 mm, lateral drift within 10 mm, contact on every stroke, at least one follow-up push and a stopped slider. X errors below are mean absolute errors including failures.

| Paired experiment | Fixed prior | Online fit | Prior X error | Online X error |
|---|---:|---:|---:|---:|
| [Initial run · three render passes](reference/franka/initial/summary.json) | 4/12 | 1/12 | 14.17 mm | 20.27 mm |
| [Same sliders · five passes](reference/franka/summary.json) | 4/12 | 12/12 | 14.00 mm | 1.12 mm |
| [New sliders · five passes](reference/franka/confirm/summary.json) | 4/12 | 12/12 | 14.23 mm | 1.77 mm |

**The first run failed despite detecting every frame.** Some moving observations were closer to the preceding camera sample. Increasing the render passes while physics was paused reduced probe X error from 1.06 to 0.24 mm on the same cases. The second run informed the fix assessment. The third used a new seed and unchanged settings. GPU load was uncontrolled and exposure time was not directly measured.

On the new sliders, mean absolute percentage errors were **6.78% for mass** and **3.08% for friction**. The sensor recorded contact on all 62 strokes. The setup assumes known object shape and colour, calibrated RGB-D and simulated pair forces. These small, controlled experiments have not been validated on hardware.

![Signed landing errors across all first-run and repeated cases](reference/franka/paired.png)

[Protocol and reproduction](docs/FRANKA.md) · [Robot setup](docs/PANDA.md) · [Vision](probe_push/vision.py) · [Identification](probe_push/contact_id.py) · [Planner](probe_push/franka_policy.py) · [Offline verifier](probe_push/franka_verify.py)

## V4 · Multi-object world model

A shared neural network predicts how pairs of moving spheres exchange momentum. It trains on two to four objects and rolls forward for six seconds from initial state, known object properties and scheduled impulses. This is a separate simulation task. The model uses object states and analytic wall dynamics.

The training run used **100,000 edge updates and 2,000 multi-step updates**. Across 64 held-out eight-object worlds, mean position error grew from **9.06 mm at 1 s** to **459.76 mm at 6 s**. The baseline that ignores pair contacts reached 542.92 mm at 6 s. The replay includes cases where a small timing error changes the next collision.

[![Validation curves and multi-object error growth](reference/world/forecast.png)](docs/WORLD_MODEL.md)

[Training recipe and all results](docs/WORLD_MODEL.md) · [Graph dynamics](world_lab/model.py) · [Weights](reference/world/best.npz) · [Dataset](reference/world/data/) · [Interactive replay](reference/world/replay.html)

## V1 · When a learned estimator fails

The first study isolates the inverse problem with a known force pulse, noisy displacement measurements and **8,064 target pushes** across Isaac Sim and MuJoCo. A learned estimator hit 284/288 in-range targets and 4/144 heavier, rougher targets. Reconstructing the motion helps identify when to fall back to an inverse solver.

[Study](PROBE_TO_PUSH.md) · [One-page PDF](output/pdf/Probe-to-Push.pdf) · [Interactive replay](reference/replay.html) · [Trial-level CSV](reference/trials.csv)

## Verify without a simulator

For a complete checkout, allow several GB of disk space. Use Python 3.12 and put a C++17-capable g++ on PATH for the native verifier. The video tools also need FFmpeg. For dependency-free scoring use the [starter](examples/franka/README.md). The full checks below use each study's own dataset and scoring rules.

```powershell
python -m pip install -r requirements-world.txt
python -m unittest discover -s tests -v
python -m return_lab.score reference/return
python -m return_lab.fork_score reference/return/forks
python -m passage_lab.score reference/passage
python -m steer_lab.audit reference/steer
python -m probe_push.verify reference
python -m probe_push.franka_verify reference/franka/initial
python -m probe_push.franka_verify reference/franka
python -m probe_push.franka_verify reference/franka/confirm
python -m world_lab.audit reference/world
python -m visual_lab.audit reference/visual
python -m asset_lab.audit reference/assets
python -m asset_lab.bay_audit reference/bay
python -m scene_lab.audit reference/scene
python -m scene_lab.motion_score reference/motion/dev dev
python -m scene_lab.motion_score reference/motion/test test
python -m scene_lab.motion_jitter reference/motion/test reference/motion/jitter
python -m joint_lab.audit reference/joint
python -m impact_lab.audit reference/impact
python -m graph_lab.audit reference/graph
python -m pose_lab.audit reference/pose
python -m unified_lab.audit reference/unified
python -m object_lab.audit reference/objects
python -m constrained_lab.audit reference/constrained
python -m spatial_lab.audit reference/spatial
python -m recursive_lab.audit reference/recursive
python -m implicit_lab.audit reference/implicit
python -m coupled_lab.audit reference/coupled
```

On Windows, `.\run.ps1 -Mode Verify` groups these checks. The full audit uses PyTorch on CPU for V23–V28. Fresh simulations use the separate Isaac Sim Python launcher. See the linked protocols for commands. Robot meshes and generated robot USDs stay local.

This independent project was inspired by the physical response tasks in [Prana Labs’ 3DSceneBench](https://pranalabs.github.io/3DSceneBench/). All experiments use custom scenes and metrics. The numbers here are specific to this repository.
