# Probe to Push · Experiment 01

## Research question

For identical sliders of unknown mass and surface friction, how useful are 300 ms of noisy motion after one known force pulse? Compare an amortized neural estimator with numerical inverse dynamics. Evaluate usefulness by actually pushing the object to a new target after a reset.

This is an independent extension inspired by [3DSceneBench response tests F2.2–F2.4 and physics hints](https://github.com/PranaLabs/3DSceneBench/blob/main/docs/reference/VERIFIERS.md#42-response). That benchmark tests generated rooms against hidden references. Its agent cannot probe the reference room. Here the observer has one interaction and direct, noisy displacement measurements. No official scores or assets are used.

## Fixed before the scored run

* One 100 × 80 × 20 mm box on a flat horizontal surface. Z up, gravity 9.81 m/s². Both contact surfaces share μ, static and kinetic coefficients equal. The simulator resolves contact, unconstrained rotations and translation in three dimensions.
* Each rollout starts at rest, settles for 250 ms, then receives a constant world +X force at the center of mass for 50 ms. No imposed velocity or target state. Record the next 3 s at 240 Hz, including t=0. A probe uses 5 N. Sensor input is 18 samples of displacement from the known initial center at 60 Hz, plus independent Gaussian noise of standard deviation 0.5 mm. No velocities, IDs or solver parameters reach the learned estimator.
* Independently randomized mass and μ within each split. Seed 20261217. Train 384, validation 64, ID test 96, all drawn within 0.16–0.34 kg × 0.10–0.32. Joint out-of-range test (OOD) 48 drawn within 0.35–0.40 kg × 0.34–0.42. The latter deliberately includes early stops. Each object is one statistical unit. Distinct object parameters are held out, geometry is shared.
* Use training labels for supervised fitting, choose a checkpoint only by validation mean squared log-parameter error. Freeze it before either test. Compare parameter-wise training median (no probe), a neural network, constrained least squares using discretized Coulomb motion, and an oracle given actual parameters. All use the same closed-form controller with forces limited to [0,20] N.
* Reset to the same initial condition for each independent target of 0.18, 0.35 and 0.55 m. One probe informs three separate counterfactual actions per method. Primary endpoint is the proportion with |x(3 s) − target| ≤ 20 mm and peak 3D speed over the final 100 ms ≤ 10 mm/s. Error refers to the center along X. Count all trials, including unsettled ones. Report mean and 95th percentile absolute error, parameter errors and paired bootstrap differences resampling whole objects (5,000 draws).
* Repeat in MuJoCo with the same split and noise arrays, using fresh MuJoCo probe observations and the frozen PhysX-trained model. Also replay unchanged PhysX MLP force commands in MuJoCo to isolate differences in simulated motion. Check timestep sensitivity by rerunning the first 24 ID and 12 OOD test objects at 120 and 480 Hz with the 240 Hz MLP commands held fixed.
* This tests a fixed probe with a reset. It does not optimize probe selection, model a robot hand, infer from pixels, test unseen shapes, or establish real-world transfer. The privileged oracle still uses an approximate contact law.

## Inverse dynamics

For pulse length T, constant acceleration input a = F/m and sliding deceleration b = μg, the continuous travel before rest is

    d = (a T² / 2) (a / b − 1)          a > b
    F = (m / 2) (b + sqrt(b² + 8 b d / T²))

During the pulse the net acceleration is a − b. After release velocity decreases by b per second until rest. The fit predicts observations with semi-implicit Euler integration, including the stop. For the first k integration steps, q = min(k,T/h) steps are powered. Replace k by the last positive velocity step if rest occurs earlier. Displacement is then

    x = h² [a q (2k − q + 1) − b k (k + 1)] / 2

This piecewise-linear form allows least squares on two columns. The fit uses broad bounds 0.08–0.65 kg and μ ranging from 0.03 to 0.80, with a discrete search for the stopping step. The controller itself uses the continuous inverse above.
