# V53–V55 · Which policy gets to control the next push?

[Terminal tree](../terminal_lab/backward.py) · [Online ranking](../terminal_lab/planner.py) · [Training log](../reference/terminal/learning/training.json) · [Promotion record](../reference/terminal/qualify/promotion.json)

**Both response updates passed the forecast checks. V46 kept the deployment slot.** On eight separate qualification layouts, the V56 challenger avoided all neighbor breaches but completed only two placements. The incumbent completed four. The [main 108-pair experiment](TERMINAL_RESULTS.md) measures both frozen controllers on new objects after this decision.

## V53 · Planning the final two pushes

In [V52](CONTINUAL_RESULTS.md), the robot often reached the end of push four without leaving the paddle room for one more useful contact. With two strokes left, V53 constructs up to 21 staging centers by stepping back 14, 29 and 49 mm along seven directions from a point 6 mm inside the safe side of the goal disk. At each center it keeps the observed yaw and checks whether the paddle can descend and sweep into the target at one of three lever arms. An approach that crosses a neighbor or exceeds the workspace fails this test.

This approximate inverse set guides the fourth push. A forward branch then recomputes reachability at its predicted yaw and neighbor positions. Up to six safe fourth-push outcomes get fifth-push proposals. The planner verifies direct finishes and two-push alternatives under five material hypotheses. Its physical veto applies to the entire predicted path. A two-push proposal can lose to a direct finish. If none survive, the arm stops.

Only the first command runs. The arm acquires another RGB-D observation, updates its estimate from hand impulse and observed motion, and screens the cached continuation again. The new state can invalidate that fifth push. The procedure is a sampled geometric search with a physics check. It cannot certify that an unsolved layout is impossible.

## V54 · Where the onset classifier enters MPC

[Class-balanced training and sensitivity tests](TERMINAL_ONSET.md) cover the two-stage ensemble. The controller scores each physically reviewed target push, using features available before execution. The output partitions target–neighbor contact edges into 0, 1 and 2+. The class scores are cost-sensitive. A 2+ label can include chatter or simultaneous contacts.

For a first-stroke worst-lane drift prediction `d` in mm, V56 adds the following cost in mm to the verified path.

```text
pressure = clip((d - 6) / 12, 0, 1)
onset cost = (1 + 6 × pressure) × (score[2+] + 0.38 × score[1])
```

Separately, the response network adjusts target XY and yaw. Its innovation is carried along the nominal path, affecting terminal distance and the reward for reaching the goal. The [selection code](../terminal_lab/planner.py) minimizes the resulting cost over feasible trajectories. Moving a neighbor keeps its original physical prediction. The estimator tracks only target contacts and the next warm start comes from the selected queue. Neither network can waive a raw five-lane veto. The ablations isolate terminal search, the explicit onset penalty, class balancing and the response updates.

## V55 · Replay and retention

The [two exploration rounds](TERMINAL_EXPLORE.md) carried a small online model across changing geometries and frictions. It selected exploratory pushes. A second learner, the [deployed response model](../terminal_lab/train.py), started from V51 and fitted the resulting visual residuals. A third model, the V54 onset ensemble, stayed frozen. Counts below refer to target pushes after the probe.

| Input | Layouts | New responses | Replay pool | Adam steps | Accepted update |
|---|---:|---:|---:|---:|---:|
| Round 1 | 12 | 30 | 559 | 96 | 100% |
| Round 2 | 12 | 29 | 589 | 96 | 100% |

Each batch contains 8 samples from the new round and 24 replay samples. A held-out stream of 23 actions from eight new layouts selects among the unchanged weights and steps of 1, ½, ¼ and ⅛ toward the proposal. The score is mean XY error in mm divided by 4, plus wrapped yaw error in degrees divided by 8, plus the response head's three-class Brier score. Only a strict decrease is eligible.

A 113-action historical retention set checks both the original V51 anchor and the last installed checkpoint. Increases above 0.10 mm, 0.18° or 0.025 Brier units veto the update. When no proposal qualifies the previous checkpoint remains active. Validation and retention records never enter optimizer batches.

| Model | Validation XY | Validation yaw | Validation Brier | Retention XY | Retention yaw | Retention Brier |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected V46 forecast | 4.441 mm | 5.51° | — | 4.071 mm | 7.88° | — |
| Initial V51 | 4.478 mm | 6.59° | 0.238 | 4.049 mm | 7.20° | 0.397 |
| After round 1 | 4.400 mm | 6.41° | 0.272 | 4.116 mm | 7.11° | 0.377 |
| After round 2 | 4.440 mm | 6.32° | 0.254 | 4.036 mm | 7.24° | 0.360 |

The composite validation loss improved from V51. The uncorrected predictor still had lower yaw error on these examples. These 23 actions participated in checkpoint selection and provide no independent evidence of generalization.

## Automatic deployment decision

The [qualification gate](../terminal_lab/promotion.py) compares complete controllers on eight further paired resets with validation geometries. To advance, a challenger must win more joint placements, have no additional breaches, and keep search p95 strictly below 120 ms.

| Controller | Joint passes | Breaches | Search p95 | Decision |
|---|---:|---:|---:|---|
| V46 | 4/8 | 1 | 121.89 ms | Retained incumbent |
| V56 | 2/8 | 0 | 109.72 ms | Rejected for lower success |

The incumbent itself exceeded the timing target in this small sample. Retention is a fallback, with no claim of passing every target. The eight layouts are a development gate, separate from the main evaluation. The saved decision identifies the actual qualification captures, source files and checkpoints. `terminal_franka.py --champion` resolves the recorded selection and falls back to V46 on stale evidence. A matched experiment explicitly runs both controllers.

[Reproduce training, qualification and the blind comparison](TERMINAL_REPRODUCE.md).
