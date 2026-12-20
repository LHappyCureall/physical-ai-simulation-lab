# V61 · Check the paddle before descent

[Geometry guard](../clearance_lab/probe.py) · [Contact screen](../reach_lab/contact.py) · [Evidence audit](../clearance_lab/probe_audit.py) · [Paired benchmark](CLEARANCE_RESULTS.md) · [Eight-layout intervention](CLEARANCE_STRESS.md)

## What happened on the 108 new layouts?

**Six V46 probes contacted an object during descent. V64 had zero early contacts and still touched the target on all 108 probes.** The guard changed 25 commands and declined none. The smallest commanded V64 gap increased from −1.586 mm to 8.093 mm. The smallest measured projected margin was 4.371 mm. Tracking and registration mean the commanded 8 mm allowance cannot be read as the achieved clearance.

| Family | Revised probes | Early contacts V46 / V64 | Minimum measured gap V46 / V64 (mm) |
|---|---:|---:|---:|
| Low | 5/27 | 0 / 0 | 0.102 / 4.502 |
| High | 9/27 | 1 / 0 | −0.974 / 4.371 |
| West | 5/27 | 1 / 0 | −0.863 / 5.006 |
| East | 6/27 | 4 / 0 | −5.299 / 4.458 |
| Total | 25/108 | 6 / 0 | −5.299 / 4.371 |

The [per-layout report](../reference/clearance/probe.json) records six discordant early contacts and 102 pairs without an early contact on either run. The exact two-sided McNemar p-value is 0.03125 for this exploratory endpoint, with no multiplicity adjustment. Whole-probe target impulse reached 1 N·s in six V46 runs and zero V64 runs. Short target motion fell from two to zero. V64 target impulse ranged from 0.077 to 0.448 N·s. The median settled displacement was 45.06 mm, compared with 44.84 mm for V46. Across both runs on all layouts the reconstructed paddle center matched the recorded center to within 0.004 mm.

**The improved opening did not increase the overall joint pass count.** Each controller passed 64/108. In the six layouts with premature V46 contact, V46 ultimately passed five and V64 passed four. In [East 002](CLEARANCE_VIDEO.md) the V64 probe moved the target 56.64 mm while the V46 probe moved it only 0.24 mm. V46 recovered and V64 missed the goal. The two controllers use separate sensor readings and differ at later stages. The paired study cannot isolate how the first push alone changes final success.

## Historical screening

Running the new check on the [V60 archive](BUDGET_PROBE.md) would change 38/216 earlier proposals, including all 16 with recorded descent contact. This is a retrospective decision check. The attached trajectories belong to the original V60 commands. The [separate intervention](CLEARANCE_STRESS.md) reuses the eight affected layouts to measure fresh executions.

## Why check the first push?

The opening stroke is an information-seeking probe. It helps estimate mass and friction from a measured response. In [V60 Low 000](BUDGET_PROBE.md), the paddle descended onto the target and accumulated more than 113 N·s of normal impulse magnitude while moving the target less than half a millimeter. This leaves little useful motion for identifying the material or reaching the goal within five pushes.

The [V61 guard](../clearance_lab/probe.py) takes the original command, a calibrated RGB-D tile scan, the observed reset poses, the goal and V22 weights. It receives no simulator poses, material labels or contact measurements. For each tile it projects the yaw-aligned square and the paddle onto their four planar edge normals. The largest separating-axis gap determines whether that tile clears the paddle. The minimum over the target and both neighbors is the commanded clearance.

* Require **8 mm** at the descent point. The allowance combines 4 mm for tracking variation, 1 mm for combined collider offsets and 3 mm for small tilt and registration errors. These are engineering allowances for this tabletop.
* Sweep the paddle in the estimated starting geometry. Require at least 8 mm of travel to reach the target, at least 1 mm of remaining drive and no direct neighbor strike through 1 mm beyond the endpoint. Preserve the existing workspace, stroke-length and duration bounds.
* Keep an admissible proposal unchanged. Otherwise back up along its heading in 2 mm increments through 40 mm. From the shortest passing start, consider endpoints shortened by 0, 6 or 12 mm. Duration tracks the new path length up to roughly 0.52 s. If the original line cannot pass, test nine approaches at 0° and ±9° with lateral offsets of 0 and ±12 mm. Stop if no command passes.
* Recompute the spatial forecast on each surviving command. Rank using target progress toward one third of the goal vector, neighbor motion, approach direction, forecast spread and information gain over 49 material hypotheses. Store the selected forecast with the new command.

## What the audit checks

The [audit](../clearance_lab/probe_audit.py) verifies reset selection, scan hashes, commands, timing and hand impulse totals. It checks the nominal opening gap independently by projecting upright boxes. For the physical reconstruction it uses joint telemetry to obtain paddle orientation, checks the center against the recorded tool position, then projects the oriented 24 × 52 × 14 mm paddle and every 26 × 26 × 32 mm tile at 240 Hz. The physical measurement uses all three objects' full 3D poses. A negative projected gap indicates XY overlap. Objects can still be separated vertically.

The sampling interval runs from descent start through the state immediately before first contact or horizontal motion, whichever begins earlier. Near height includes samples with paddle bottom minus highest object top ≤ 2 mm. An **early contact** requires a paddle impulse above 10⁻⁷ N·s on any body during approach or descent. Target impulse sums normal magnitudes over the entire first stroke. A high impulse reaches 1 N·s. A short displacement means less than 10 mm of settled target XY motion.

The guard does not monitor contact during descent, model every possible tracking deviation or protect against a moving target striking a neighbor. Upright initialization, calibrated views, visual cues and known tile dimensions limit generalization. The 8 mm threshold gives no physical safety guarantee outside the tested conditions.

## Reproduction

Use the [analysis environment](../requirements-world.txt) with the V22 checkpoint and both complete paired archives present. The default command recomputes and compares against [the published report](../reference/clearance/probe.json). For a fresh V64 root, append `--publish` once. The audit refuses to replace a report.

```sh
python -m clearance_lab.probe_audit reference/clearance
python -m unittest discover -s tests -p "test_clearance_probe.py"
```
