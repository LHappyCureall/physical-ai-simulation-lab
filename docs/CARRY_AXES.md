# V166 · Joint correction for a short push and lateral drift

[Controller](../carry_lab/axes.py) · [Fitting code](../carry_lab/axes_fit.py) · [Measurements](../reference/carry/axes/fit.json)

At each visible feedback sample we estimate how far the object will travel before it settles. The inherited V151 estimate uses measured movement, image velocity, the previous servo request, estimated physical properties and remaining command time. V166 fits its residual using a shared robust weight for the two axes. The forward model uses reflection-invariant features. The transverse model uses signed features that reverse with the left axis. Only the label uses the simulator's settled pose.

Training uses the V152 and V156 recordings. V160 chooses separate shrinkage factors of 0.875 forward and 0.625 left. We then checked 652 time samples in V164, which are correlated within trajectories. The mean vector error changed from 3.179 to 3.161 mm. The lateral mean absolute error fell from 1.651 to 1.612 mm, while forward error rose from 2.330 to 2.337 mm and P95 rose from 8.15 to 8.27 mm. Both predictors identified 356 of 376 short samples. These modest changes motivate a separate closed-loop ablation.

The controller enumerates 42 small increments in the push frame. It models coupling using the historical [two-axis response](../belief_lab/joint_fit.py) scaled by remaining time. Each option must reduce predicted error at 55%, 100% and 125% response. The cost combines mean and worst error plus a correction penalty. Forward compensation is limited to 3 mm and transverse compensation to 1.8 mm before damping. The resulting request is capped at 6 mm in norm. A brake, missing object, excessive drift, unsafe forecast or insufficient remaining time disables the extra request. The simulator applies its usual rate limit afterward.

Run `python -B -m carry_lab.axes_fit` to rebuild and compare the fit, and `python -B -m unittest discover -s tests -p test_carry_axes.py` to check the controller.
