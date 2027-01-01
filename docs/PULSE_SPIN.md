# V171 · When does a predicted turn warrant another image?

[Forecast](../pulse_lab/spin.py) · [Training](../pulse_lab/spin_fit.py) · [Checkpoint](../reference/pulse/world/weights.npz) · [Fit and historical scores](../reference/pulse/world/fit.json) · [Physical repeat analysis](../pulse_lab/spin_repeat.py)

**On the V168 holdout, V171 flagged 48 of 53 extreme events. V167 flagged 45.** The additional coverage cost 18 more camera requests. A retrospective control using the same number of requests also caught 48 events. These recordings give no evidence of a recall advantage at equal request volume.

Four-push accuracy also remains open. V171 reduced the count of endpoint errors over 30° from seven to six, but mean error rose from 13.29° to 14.39° on 45 complete paths. The paired 95% bootstrap interval for the mean improvement spans −2.69° to +0.59°. We retained the frozen challenger for a prospective closed-loop test and left the deployment decision to the independent evaluation.

## Two changes to V167

1. **Estimate a signed yaw correction.** Start with the [V167 contact memory](CARRY_SPIN.md). Project occupied target tiles into the proposed push frame. Weight exposed tiles using their estimated arrival order and transverse overlap with the paddle. The transverse lever arm, available forward travel, accumulated turn and angular alignment of tile faces help estimate the residual. A second linear term scales with the largest event probability seen in the command prefix. Apply a horizon-specific gain, cap the change at ±20° and rotate the target quaternion. The model leaves estimated translations, peer poses and the inherited radius unchanged. This is a learned geometric approximation of the effect of torque.
2. **Adapt the camera request threshold.** V171 keeps V167’s event probability. The decision threshold falls when earlier visual innovations or peer motion are large, the tile load is off center or the visual ensemble disagrees. The threshold equals the calibration intercept plus 0.4 times the difference between mean and current urgency, clamped to [0.05, 0.95]. It ranged from 0.050 to 0.254 on the V168 holdout. One request can insert several frames. The separate second-push scheduler chooses their timing.

Both components use completed measurements and the proposed command prefix. Future observations and simulator state are excluded from inference. The live controller evaluates the first command, while the offline forecast accepts up to four recorded commands and predicts their effects from the initial observation. The inherited `refresh_score` stores the probability, `trigger_threshold` stores the cutoff and `refresh_requested` records the decision. For compatibility, the full model’s `memory_shift_deg` field reports the latest signed correction added to V167. The `nospin` control uses V167 and its original fixed threshold.

## Training and calibration

The training set combines both controllers from V152 and V156 with V160’s full controller. The 324 layouts contribute 1,500, 960, 509 and 197 eligible windows at horizons one through four. Within each horizon we give each layout one vote across arms and overlapping suffixes. The signed yaw fit uses a six-degree Huber loss with ridge regularization.

We selected regularization, gains and the request intercept using V164. Depth one gets its own gain because it affects live ranking. The other gains balance per-horizon and pooled losses, with extra weight on the four-step endpoint. The four selected multipliers were 0.25, 1.50, 1.75 and 1.75. The request intercept targeted 22.5% of V164 first-step forecasts before clipping. The realized rate was 69/325. Mean four-step error on those calibration layouts fell from 12.85° to 11.77°.

## V168 historical holdout

We evaluated the saved V168 full-controller commands with both predictors using the same two-push or longer history where available. The initial forecast after the probe has one completed push. Each step uses its available prefix only. These diagnostic forecasts do not change how V168 executed the recorded actions.

| Post-probe horizon | Windows | V167 mean | V171 mean |
|---|---:|---:|---:|
| One | 306 | 5.30° | 5.29° |
| Two | 199 | 7.39° | 7.21° |
| Three | 108 | 10.58° | 10.33° |
| Four | 45 | 13.29° | 14.39° |

The event definition is unchanged. An absolute target yaw increment over 30° or a V159 attitude error over 30° qualifies. The table below counts first-step predictions before each issued post-probe command.

| Trigger | Requests | Events detected | Recall | Precision |
|---|---:|---:|---:|---:|
| V167 fixed threshold | 56 | 45/53 | 84.9% | 80.4% |
| V171 adaptive threshold | 74 | 48/53 | 90.6% | 64.9% |
| Highest 74 probabilities in hindsight | 74 | 48/53 | 90.6% | 64.9% |

The two 74-request policies agreed on 69 requests. Ranking an entire evaluation panel is a retrospective comparison only. Both models share a Brier score of 0.0431 because they estimate the same event probabilities.

A separate replay allowed one restart after a predicted event. It used a later observation on 25 of 45 complete paths and averaged 8.54° across all 45. Matched random timing averaged 10.28°. The interval for the timing gain spans −0.66° to +4.50°. The restart shortens the forecast and cannot meet the four-step open-loop criterion.

## Repeated third-push diagnostic

For each eligible historical V168 start, compare the original and alternative third contact, each repeated twice. Keep only starts with both assignments executed on both repetitions from an identical physical and visual prefix. The simulator runs the V168 controller after the intervention. V171 scores those runs offline, using only the two completed contacts and the chosen third command. The third push ends at its own tick boundary, before any later retreat. The resulting labels describe repeatability under V168 execution. These starts overlap the V168 holdout and are excluded from the new independent panel.

The [repeat script](../pulse_lab/spin_repeat.py) checks V167 predictions against issued logs and reports agreement, paired SO(3) errors, the worse repetition per command, event recall and a matched-volume control. It resamples whole starting layouts within each scene. Both assignments and both repetitions stay together in each bootstrap draw. The [independent rollout audit](../pulse_lab/spin_rollout.py) separately reconstructs live V172 commands, thresholds and trigger flags.

[Replayed branches](PULSE_BRANCHES.md) yielded 260 eligible executions. The event labels agreed across both runs of all 130 commands, with only five commands producing events. [One-step SO(3) error](../reference/pulse/world/repeated.json) at the third contact fell from 5.112° to 5.046°. On the ten event executions it changed from 23.495° to 23.492°. V171 captured eight of these ten events with 36 requests. V167 captured six with 14. At 36 requests, taking the highest probabilities also captured eight. These are historical one-step comparisons on repeated commands. The independent four-step evaluation uses new layouts.

## Reproduce

From the repository root, run these commands using the project’s scientific Python environment. The first command refits and checks the frozen weights. The third reads the completed branch archive. The last command runs the module tests.

```powershell
python -B -m pulse_lab.spin_fit
python -B -m pulse_lab.spin_repeat --holdout
python -B -m pulse_lab.spin_repeat
python -B -m unittest discover -s tests -p test_pulse_spin.py
```
