# V54 · Forecasting contact during a Franka push

[NumPy inference](../terminal_lab/onset.py) · [Training](../terminal_lab/onset_train.py) · [Weights](../reference/terminal/onset/weights.npz) · [Validation and scores](../reference/terminal/onset/training.json) · [Sensitivity checks](../reference/terminal/onset/assessment.json)

**Class balancing recovered four additional no-contact strokes and one additional single-contact stroke. It missed 26 more strokes with multiple contact edges.** These results come from 134 historical target pushes held out of V54 training. This experiment measures contact classification only. Robot success and planning latency require separate online tests.

## From a candidate action to a forecast

The [V50 free-body study](CONTINUAL_LONG.md) ranked body contacts in 100 ms bins during prescribed force sequences. V54 learns directly from Franka recordings with new weights. Each prediction covers the full next target push. A channel activates when its measured target–neighbor impulse exceeds 1e−7 N·s at 240 Hz. We count rising edges on the two channels separately and reset both at the start of a stroke, matching [V51](../continual_lab/response.py). Two simultaneous neighbors or two reactivations of the same neighbor can both produce class 2+.

The [experience reader](../continual_lab/experience.py) supplies 26 causal features from the observed pose, proposed command, predicted endpoint, estimated material properties and previous hand impulse. Five additional quantities come from these features alone. They are the initial relative center distance, minimum distance along the predicted straight segment, closest approach time fraction, reduction in distance and absolute lateral offset. These geometric approximations inherit the clipping of the original inputs. Future measured motion enters only data eligibility and labels.

Each network has a 24-unit tanh hidden layer. Two logistic outputs estimate contact score $a$ and conditional multiple-edge score $b$. Each ensemble averages three vectors $(1-a, a(1-b), ab)$ with seeds 54011–54013. Only strokes with an edge supervise the second logistic output. The balanced objective gives each count class equal total weight. The uniform control gives each stroke equal weight. Treat both outputs as ranking scores. Class balancing changes the effective prior.

```python
from continual_lab.response import features
from terminal_lab import onset

nets = onset.load()  # once per controller
x, _ = features(start, commands, predicted_end, mu, mass, previous_impulse)
scores = onset.predict(nets['balanced'], x)  # N by 3, ordered 0 / 1 / 2+
```

## Historical split and evaluation

The trainer recomputes the [V51 archive](../reference/continual/learning/training.json), checks the saved examples and independently recounts each impulse channel. The 559 training strokes span 194 layouts from the archive and V49–V50 exploration roles. Class counts are 73, 85 and 401. Repeated actions and paired V49 active/passive layouts stay in the same fold. Five-fold cross-validation selected 20 full-batch Adam updates by maximizing mean balanced accuracy across the two variants, with a common stopping point and training-fold normalization. The search used 10, 20, 40, 80, 120, 200 and 320 updates.

The historical retention and validation roles supply 46 held-out layouts with 25, 12 and 97 strokes per class. These roles appeared in earlier studies. No V52 or later recordings enter this experiment.

| Objective | No-edge recall | Single recall | 2+ recall | Macro recall | Accuracy | Any-edge AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 20/25 | 0/12 | 65/97 | 49.00% | 63.43% | 0.957 | 0.504 |
| Balanced | 24/25 | 1/12 | 39/97 | 48.18% | 47.76% | 0.961 | 0.655 |

Recall uses the largest class score. Average precision (AP) ranks all 134 strokes by $a$, with 109 positives. Brier sums squared errors over all three classes. The balanced-minus-uniform macro recall difference was −0.82 percentage points with a paired 95% interval of [−7.86, 7.30] from 10,000 whole-layout bootstrap resamples. Neither model reliably identifies single edges.

**Boundary sensitivity.** In 70 of 693 strokes, including 17 held-out strokes, contact continued through the action boundary. Carrying the previous tick into each stroke changed the held-out counts to 26, 13 and 95. Requiring 24 quiet ticks per channel before counting a fresh onset changed them to 31, 70 and 33. With this 100 ms gap, balanced and uniform any-edge AP fell to 0.882 and 0.881. Frequent threshold crossings can inflate the apparent number of distinct impacts.

## Reproduce on CPU

From the repository root, the first two commands refit and verify the archived networks and independently recompute the boundary checks.

```powershell
python -m terminal_lab.onset_train
python -m terminal_lab.onset_train --assessment
python -m unittest discover -s tests -p 'test_terminal_onset*.py'
```

To create a new copy, pass `--out runs/v54-onset --publish` to both training commands in order. Deployment uses only NumPy and the saved weights.
