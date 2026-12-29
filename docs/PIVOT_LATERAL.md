# V134 · Identifying how much the target moves sideways

[Code](../pivot_lab/lateral_control.py) · [Physical branches](PIVOT_BRANCHES.md) · [Fit and measurements](../reference/pivot/lateral/fit.json) · [Return policy](PIVOT_POLICY.md)

The robot needs the local response to a change in the endpoint of an applied push. For a nominal travel direction $u$, let $v=(-u_y,u_x)$ be its left normal. Record the target positions $x_L$ and $x_R$ at the end of the actual left and right third pushes, before any subsequent contact. The centered finite difference

$$
g = v^T(x_L-x_R) / (0.008\,\mathrm{m})
$$

estimates millimeters of target travel per millimeter of endpoint change. A negative response is possible under rolling, sliding and redirected contact. This is a net response including the V132 feedback law, measured over two separate rollouts. The historical simulator poses provide labels. Inference uses only visual poses, goal and command geometry.

A five-parameter linear fit uses an intercept, command length, projected remaining distance, cross-track contact offset and nearest neighbor distance. We scale and clip those inputs and solve eight iteratively reweighted ridge systems. The weight drops inversely with the absolute residual above 0.35. The last checkpoint of each family stays out of the fit.

| Checkpoints | Count | Median measured slope | Negative | Fit MAE | Training median MAE |
|---|---:|---:|---:|---:|---:|
| Training | 20 | 0.149 | 6 | 0.266 | 0.290 |
| Held out | 4 | 0.044 | 2 | 0.115 | 0.182 |

The fitted response matched or improved on the constant median in this small holdout. These four states cannot establish generalization. The physical no-servo comparison separately measures control outcomes.

## Applying the response

On target pushes three through five, V134 preserves the earlier longitudinal request and adds a bounded lateral change. The two latest valid camera frames estimate up to 50 ms of target motion. Corrections require progress of at least 3 mm, a target within 55 mm of its goal, visible neighbors below 14 mm of measured drift, and a slope estimate of at least 0.12. The cross-track error must reach 3 mm. Gains range from 0.14 to 0.46. A correction may add at most 1.25 mm to the previous controller's lateral request, within a total norm bound of 10 mm. A strong brake, missing measurement, large jump or lift suppresses the extra action.

The three training interventions all occurred on the third push. Applying this estimate later in a trajectory is an extrapolation. Verify the model using `python -B -m pivot_lab.lateral_control` and run controller tests with `python -B -m unittest discover -s tests -p 'test_pivot_lateral.py'`.
