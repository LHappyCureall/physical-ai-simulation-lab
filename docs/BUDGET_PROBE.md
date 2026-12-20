# V60 · Did the shared first push land on top of the target?

**Eight of 108 V60 layouts showed premature contact in both arms.** The recorded paddle trajectory places its footprint over the target while the robot is still descending. In seven pairs the paddle starts its horizontal stroke about 23 mm too high, consistent with bearing down on the top face. The archived V56 comparison has no such events in 108 pairs. **All pairs remain in the benchmark.** This retrospective audit changes neither the controller nor the scores.

## Low 000, step by step

In [the V60 run](../reference/budget/paired/low/full-000.json), the commanded probe clears the target by 1.724 mm in plan view. At the start of descent, measured clearance is 1.964 mm. Immediately before the first detected contact at zero-based tick 214, the paddle center is 2.519 mm ahead of its command in X. The projected margin has fallen to −0.852 mm. The paddle bottom is only 0.717 mm above the top of the target, within the two colliders’ combined 1 mm contact offset.

The horizontal phase starts with the paddle center at 139.454 mm. The target top sits near 132 mm, and the paddle half-height is 7 mm. The intended center height for a side push is 116 mm. Contact persists for 163 active ticks across descent (30.119 N·s), push (77.458 N·s) and lift (5.768 N·s). The largest single tick contributes 1.384 N·s. The 113.346 N·s stroke total reflects sustained loading, with only 0.329 mm of settled target motion. [V46 on this layout](../reference/budget/paired/low/v46-000.json) records 113.274 N·s and 0.301 mm.

## Across families

Each layout has two executions, V46 and the full controller of that study. Both use the legacy first-probe rule. Their observations can differ. Across V60 the largest paired difference in any commanded XY coordinate is 10.001 mm and the largest duration difference is 60 ms.

| Study and family | Pairs | Minimum commanded gap (mm) | Projected overlap | Near-height overlap | Contact on descent | High impulse | Short moves V46 / full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V56 Low + High | 108 | 10.205 | 0 | 0 | 0 | 0 | 0 / 0 |
| V60 Low | 27 | 1.720 | 1 | 1 | 1 | 1 | 1 / 1 |
| V60 High | 27 | 1.745 | 2 | 2 | 2 | 2 | 1 / 1 |
| V60 West | 27 | 0.310 | 6 | 5 | 5 | 5 | 3 / 3 |
| V60 East | 27 | 3.560 | 1 | 0 | 0 | 0 | 0 / 0 |
| V60 total | 108 | 0.310 | 10 | 8 | 8 | 8 | 5 / 5 |

Overlap, descent contact and high impulse columns each count pairs where **both** arms triggered that check. These checks had no one-sided cases. All commanded footprints and all measured footprints at the start of descent were clear. West 010 and East 016 overlapped in projection only while higher up, with no premature contact. Four pairs had short moves in both arms and another two in one arm each.

The V56 target impulse ranged from 0.072 to 0.401 N·s with median 0.166 N·s, and motion ranged from 30.253 to 63.270 mm with median 44.831 mm. The V60 medians were 0.188 N·s and 43.478 mm across 216 strokes. The extreme cases account for the wide range in the new study.

### All affected V60 pairs

Gaps and center heights are from the full arm. The two entries in each impulse and movement cell follow V46 / V60 order. The near gap is the minimum signed projected clearance at near height through the last pre-contact state.

| Layout | Command gap (mm) | Near gap (mm) | Push start Z (mm) | Target impulse (N·s) | Settled motion (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low 000 | 1.724 | −0.852 | 139.454 | 113.274 / 113.346 | 0.301 / 0.329 |
| High 005 | 2.663 | −0.113 | 115.934 | 1.188 / 1.259 | 51.360 / 54.522 |
| High 024 | 1.745 | −0.875 | 139.072 | 140.260 / 140.096 | 0.082 / 0.086 |
| West 002 | 0.501 | −2.071 | 139.360 | 118.750 / 118.680 | 3.855 / 11.672 |
| West 003 | 1.768 | −0.825 | 139.309 | 118.882 / 118.958 | 0.680 / 0.764 |
| West 006 | 0.413 | −2.212 | 139.514 | 120.536 / 120.881 | 22.711 / 0.576 |
| West 007 | 0.541 | −2.049 | 139.358 | 119.442 / 119.445 | 21.698 / 21.662 |
| West 023 | 0.362 | −2.252 | 139.378 | 120.140 / 120.153 | 0.011 / 0.016 |

High 005 recovered side-push height after a glancing contact. West 002 and West 006 show why the common contact flag alone cannot establish identical execution or final outcomes.

## How to reproduce the diagnosis

Run from the repository root with NumPy, SciPy and both studies’ paired recordings present. The default command recomputes and checks the [published audit with per-run hashes](../reference/budget/probe.json).

```bash
python -m budget_lab.probe_audit reference/budget
python -m unittest discover -s tests -p "test_budget_probe*.py"
```

The [audit](../budget_lab/probe_audit.py) verifies study manifests, resets, goals, first commands and total hand impulses. It uses the [family layouts](../budget_lab/robot.py), [collision geometry](../pose_lab/geometry.py) and [Franka scene](../probe_push/franka_scene.py). The [tests](../tests/test_budget_probe.py) cover the diagnostic logic.

- **Geometry.** Reconstruct orientation from seven Panda joints and the 155 mm hand-to-tool offset. The largest center discrepancy against the recorded tool center was below 0.004 mm across both studies. Use measured centers and project the oriented 24 × 52 × 14 mm paddle and each 26 × 26 × 32 mm target tile into XY. Check normals to all six projected box axes. A positive maximum separating-axis gap means that tile is clear. The smallest gap across tiles is the target margin. Its magnitude is an axis measurement and cannot establish 3D penetration depth.
- **Timing.** At 240 Hz, evaluate states from the start of descent through the state just before the first target impulse or the start of the horizontal stroke, whichever comes first. Near height means paddle bottom minus highest target top ≤ 2 mm. This check includes any negative vertical clearance. The commanded check uses the nominal downward orientation and the target pose at descent start.
- **Flags.** A stroke is affected if any descent tick exceeds 10⁻⁷ N·s of hand-to-target impulse, total target impulse reaches 1 N·s, or settled XY displacement is below 10 mm. These exploratory thresholds were chosen after inspecting Low 000. Geometry is scored separately. The impulse total sums per-tick normal impulse magnitudes across approach, descent, push, lift, park and settling. It cannot reveal the contact direction or net vector momentum transfer.

The reduced clearance on some new irregular layouts makes the observed lateral tracking excursion consequential. Shape, reset distribution and material also vary between studies, so the comparison cannot isolate shape or estimate the success gain from fixing the probe. A follow-up experiment should check the swept footprint with a tracking allowance, retract on premature contact and evaluate that change on fresh paired layouts.
