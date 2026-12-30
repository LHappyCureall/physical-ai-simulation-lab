# V154 · Learning from noisy RGB-D images

[Pixel randomization](../steady_lab/vision_noise.py) · [Training](../steady_lab/vision_fit.py) · [Online estimator](../steady_lab/vision.py) · [Measurements and source hashes](../reference/steady/vision/fit.json) · [Weights](../reference/steady/vision/weights.npz)

A learned correction on top of the [V149 recursive estimator](BELIEF_VISION.md) reduced mean tabletop position error from **0.209 to 0.175 mm** on visible objects in noisy held-out images. Registration found only **22.0%** of possible object observations under this stress test. The correction improves localization when a pose is available. It cannot recover a hidden object.

## What was randomized

The trainer uses the full-controller runs on all 108 V148 paired layouts. It reserves all 108 V152 paired layouts for evaluation. Each trajectory and its disturbed copy stay in the same partition. Four families contribute 27 layouts each. The fit covers 289 training strokes and the evaluation covers 296 held-out strokes. Both counts exclude the probe.

We perturb the archived overhead and oblique RGB-D pixels during pushing and lifting, before rerunning the [registration solver](../unified_lab/vision.py). The camera logs retain object-class pixels and have zeros elsewhere. Each camera draws a persistent channel gain, depth bias and depth noise scale for the trial. Other draws vary by exposure or pixel. All random draws use seed 154073 together with the partition, scene and layout indices.

| Disturbance | Sampling rule |
|---|---|
| RGB gain and noise | Independent gains from 0.78 to 1.18 per channel. Gaussian noise with standard deviation 6 on the 0–255 scale |
| Depth bias and noise | Bias from −0.15 to 0.15 mm. Gaussian noise with standard deviation from 0.04 to 0.23 mm |
| Missing depth | Each exposure draws a hole probability from 0 to 5% |
| Depth outliers | 1.2% probability per pixel, random sign and magnitude from 2 to 8 mm |
| Occlusion | 22% probability per nonempty exposure. A rectangle centered on a random foreground pixel removes color and depth. Side lengths range from 10 to 32 pixels |

The training perturbations cover 4,311 camera frames. The held-out perturbations cover 4,330. The [secondary view](../focus_lab/view.py) can help only when an image was actually recorded at the same tick. A simulated outage cannot trigger a new image retroactively. Calibration, the starting observation, commands and physical trajectories stay fixed. The disturbance ranges describe a synthetic stress test. Transfer to a physical camera needs separate testing.

## Causal correction

The frozen V149 estimator retains its own per-stroke recurrence. At each exposure the new model sees the raw fit, its filtered pose, the last available pose, the pre-stroke observation and a flag for reappearance after a gap. Its 48 features include apparent face tilt, height change, small displacements and interactions with the preceding correction. The physical XY center at the exposure tick supplies the training label. Only visible rows enter the fit.

The trainer fits two coordinate residuals with ridge coefficient 8 and six iteratively reweighted solves. The residual weight begins to decrease above 0.30 mm. Each new coordinate change is bounded to 0.35 mm and the overall change from the raw measurement to 0.80 mm per axis. The orientation, descent checks and missing-body masks follow V149.

The trainer estimates a diagonal uncertainty floor in 16 groups formed from apparent height change, tilt, displacement from the starting center and reappearance. Residuals are clipped at 1 mm per axis before squaring. Each group receives the equivalent of 20 pooled observations to temper estimates from sparse groups. Visible rows take the larger of the learned floor and inherited variance on each axis. Missing rows retain growing uncertainty until the object reappears. The controller receives the largest radial scale over the three objects. This scale is an empirical diagnostic with no guaranteed coverage.

## Held-out measurements

Each evaluation uses 2,791 primary feedback exposures with three possible object rows per exposure. Clean images produced 6,557 visible rows out of 8,373. With randomization, 1,839 rows remained visible. The four estimators in each row of the table below share exactly the same visible measurements.

| V152 input | Metric | Raw fit | V149 | New model trained on clean data only | V154 with randomization |
|---|---|---:|---:|---:|---:|
| Original | Mean XY error, mm | 0.262 | 0.108 | 0.102 | 0.102 |
| Original | XY error P95, mm | 0.657 | 0.295 | 0.264 | 0.266 |
| Perturbed | Mean XY error, mm | 0.525 | 0.209 | 0.310 | 0.175 |
| Perturbed | XY error P95, mm | 0.940 | 0.512 | 0.632 | 0.473 |

On perturbed images the new model trained only on clean observations performed worse than V149. Adding the randomized examples reduced the new model's mean error by 43.8% relative to its clean-only fit and by 16.5% relative to V149. On the original images, the two new fits were close and the clean-only fit had a slightly lower P95. Four original measurements still exceeded 2 mm after correction. Missing rows contribute to coverage counts and never count as zero-error predictions.

The number of estimates outside twice the reported radial scale fell from 540 to 278 on original images and from 411 to 109 on perturbed images. Larger reported uncertainty contributed to that change. For example, the mean radial scale on perturbed images rose from 0.144 to 0.208 mm. These are fixed-observation comparisons. Evaluating the resulting actions requires new physical continuations.

## Reproduce the fit

Use the [analysis environment](../CONTRIBUTING.md) and the published V148 and V152 recordings. The default command reruns image randomization and training on CPU, then checks the saved coefficients and measurements. It keeps the published files unchanged.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m steady_lab.vision_fit
python -B -m unittest discover -s tests -p 'test_steady_vision.py'
```
