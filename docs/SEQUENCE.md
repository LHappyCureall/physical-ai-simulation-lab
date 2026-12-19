# V37–V38 · Can Franka make room before pushing?

[Static fits and offline search](SEQUENCE_OFFLINE.md) · [Long-horizon training](SEQUENCE_LONG.md) · [Scores](../reference/sequence/scores/) · [Planner](../sequence_lab/planner.py) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/sequence/replay.html)

**V38 passed 9 of 24 three-push layouts. V36 passed 7 on the same resets.** Both placed the target correctly 11 times. V38 disturbed the neighbors beyond tolerance less often, but mean target error rose by 0.71 mm. The sample does not establish an improvement in joint success.

[![Franka uses a short eccentric contact on the red neighbor before pushing yellow](../reference/sequence/franka.png)](../reference/sequence/make-room.mp4)

## Two ways a push can end

* [Make room](../reference/sequence/make-room.mp4) shows low-friction primary layout 004. In the [original closed loop](../reference/sequence/robot/low/sequence-004.json), the arm moved the red piece 14.04 mm and turned it 9.28° on push two. The last push put yellow 8.18 mm from the goal. Maximum endpoint drift was 14.55 mm. We [reexecuted the recorded commands](../sequence_demo.py) to film the arm from the side. The film displays **its own** 9.81 mm miss and 13.61 mm drift, along with the original planning times. The [largest center discrepancy](../reference/sequence/film.json) across all ticks and bodies was 1.99 mm. The replay contributes no extra trial.
* [Detour and breach](../reference/sequence/detour.mp4) is the live closed-loop recording of primary low 000. A planned detour left the target just 9.27 mm from its goal. The neighbor moved 32.97 mm, so the trial failed.
* [Five pushes](../reference/sequence/five-push.mp4) follows extended low 000 in closed loop. After two planned detours the arm finished 8.10 mm from the goal with 17.57 mm maximum endpoint drift. This trial belongs to the separate extended study.

The films play at the simulated 15 Hz camera cadence with a two-second hold on the final score. The white disk in the top view represents the 10 mm tolerance. The larger dashed studio ring marks the goal location for visibility. The top view uses recorded simulation state for explanation. Only RGB-D estimates and a total hand impulse per stroke go to the controller.

For every original trial, save the [HTML viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/sequence/replay.html) locally and open it offline. Switch policies on the same scene. The dashed forecast action can change after the next observation. The table always reports the final physical score.

## What V37 found

The [offline audit](SEQUENCE_OFFLINE.md) revisited all 24 ordinary V36 Full layouts from the previous study. On the 16 failures with no reviewed final hit, another 54,093 admissible last strokes produced one nominal hit and none robust to all five material points. At the earlier decision, expanded two-stroke search increased nominal coverage across the full sample from 4 to 7 of 24. These are forecasts. Allowing the nearest neighbor both rotation and up to 20 mm translation yielded a static fit on every layout, including 17 for which the expanded post-probe search still failed. This motivated offering deliberate contact with the neighbor before the last push.

[![Four static goal-fit conditions](../reference/sequence/offline/fit.png)](SEQUENCE_OFFLINE.md)

## V38 controller and ablations

In local Isaac Sim 6.2.0-rc.14, an articulated Panda drives a fixed-orientation paddle at 240 Hz. The target and two neighbors are irregular compound bodies. All trials begin with the same probe policy. The robot scans the separated pieces, then estimates the three poses from overhead RGB-D after every stroke. It updates the material posterior using completed target strokes only. A deliberate obstacle push never enters the target identification history.

* **V36 Full** runs the [frozen previous policy](REACH.md) including its value and risk heads.
* **One step** greedily searches direct target contacts with the new goal offsets and local endpoint refinement.
* **Target only** adds a receding two-contact horizon. It considers staging and bypasses, with the target as first contact on every stroke.
* **V38 Sequence** also allows a single deliberate first contact on the neighbor nearest the goal per episode. It samples short strokes with offsets up to 34 mm, aiming to rotate or displace that piece. Geometry checks reorder only the tested body. Dynamics keep material and shape identities fixed.

The [candidate generator](../sequence_lab/actions.py) checks workspace, approach clearance and the entire straight paddle sweep against stationary scanned tiles. It cannot guarantee that the moving pieces will clear one another. A nominal six-degree-of-freedom forecast ranks staging poses by distance, lateral bend, displacement and tile overlap at a goal offset. Up to seven parents include reserved slots for a detour and up to two obstacle moves with predicted drift ≤19.5 mm. This fixed beam width means a move can displace a target candidate even when the selected push is target-first. A detour means over 10 mm of predicted transverse progress away from the nearest neighbor, measured relative to the straight target path.

For each parent, the planner casts up to 12 new terminal rays from its predicted pose. The last decision uses up to 104 direct rays plus the saved continuation and local refinements. Up to six finalists receive contact solves over five target-material points. The cost rewards simultaneous placement and drift margins within each scenario, penalizes worst-case error and reserves drift margin above 14 mm on the first step of a two-step queue. The arm executes only the first command. A continuation must pass a new access check after the next camera measurement. The planner can stop within 9.5 mm or when no admissible first stroke remains.

The deployed world model uses the frozen V33 contact and spin networks, V34 native implicit solver and V35 recursive correction. The V38 ranking drops the V36 learned value and risk terms. Comparisons against V36 change several components. The target-only comparison isolates the change in the available contacts and how they share the beam. The [separate long-horizon branch](SEQUENCE_LONG.md) trained a recurrent forecast fusion model and a reset-memory control. On eight newly captured 84 s worlds the recurrent readout averaged 89.95 mm / 96.57°, against V33's 94.75 mm / 101.00° and a fixed blend's 88.63 mm / 95.38°. It stays offline.

## Matched evaluations

The **three-push** limit includes the probe. Final XY miss must be ≤10 mm. Both neighbors must remain within 20 mm of their respective reset centers at every push endpoint. Means use whole layouts. Drift is the maximum across both neighbors and all endpoints. The secondary check uses every physics tick. All failures, stops and solver flags remain in the archives.

| Study and controller | Miss mm | Drift mm | Within 10 mm | Breaches | Joint | Search p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|
| Primary · V36 | 11.61 | 23.85 | 7/12 | 5/12 | 3/12 | 106.63 / 111.59 |
| Primary · One step | 8.59 | 27.90 | 10/12 | 8/12 | 3/12 | 104.87 / 106.87 |
| Primary · Target only | 11.86 | 21.60 | 8/12 | 5/12 | 5/12 | 125.53 / 171.43 |
| Primary · Sequence | 12.77 | 22.38 | 7/12 | 4/12 | 5/12 | 121.83 / 129.33 |
| Repeat · V36 | 14.33 | 20.75 | 4/12 | 5/12 | 4/12 | 97.15 / 111.57 |
| Repeat · Sequence | 14.59 | 18.58 | 4/12 | 3/12 | 4/12 | 106.86 / 109.37 |

The [primary study](../reference/sequence/scores/robot.json) uses seeds 38062 and 38063. Target only and Sequence each succeeded in four common layouts and one unique layout. The [independent repeat](../reference/sequence/scores/confirm.json) uses seeds 38072 and 38073 and unchanged settings. Each study has six low- and six high-friction targets, with paired masses from 0.132 to 0.318 kg. The geometry family is shared with V36, the reset samples are new.

[Across the 24 matched layouts](../reference/sequence/scores/summary.json), V38 gained four successes and lost two. Both passed five and neither passed 13. The two-sided exact McNemar p-value is 0.6875. Mean drift fell from 22.30 to 20.48 mm, with breaches falling from 10 to seven. The paired 95% bootstrap interval for drift reduction was [−1.94, 5.26] mm. Mean miss rose from 12.97 to 13.68 mm, with a reduction interval of [−3.76, 2.27] mm. Both policies' success counts were unchanged under the every-tick check.

V38 deliberately moved a neighbor in eight of those layouts. All eight recorded paddle contact with that body. The mean center displacement over the stroke was 14.48 mm and mean orientation change was 10.69°. Three of those eight episodes passed. All eight planned detours exceeded 10 mm of measured transverse motion. These selected actions are observational subsets.

## Five-push extension and timing

[Twelve additional layouts](../reference/sequence/scores/extended.json), seeds 38082 and 38083, allow up to five pushes including the common probe. The search still looks ahead at most two strokes, then replans. The extra strokes and the different resets prevent attributing a change relative to the primary study to horizon alone.

| Controller | Miss mm | Drift mm | Within 10 mm | Breaches | Joint | Every-tick joint | Search p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target only | 16.46 | 20.92 | 5/12 | 4/12 | 3/12 | 3/12 | 135.40 / 150.50 |
| Sequence | 14.44 | 17.70 | 9/12 | 2/12 | 7/12 | 6/12 | 122.99 / 153.12 |

Sequence retained all three target-only successes and gained four, with a two-sided exact McNemar p-value of 0.125. Only two of the four gains involved a deliberate neighbor push. Giving those moves beam slots can also change the target-first choice. All four issued obstacle strokes made physical contact. In high-friction case 002, endpoint drift reached 19.97 mm but the continuous trace reached 20.27 mm. That trial fails the stricter check. A controller intended to bound motion throughout a stroke would need a within-stroke constraint.

### Online compute

The [timing summary](../reference/sequence/scores/summary.json) counts 96 probes, 232 post-probe searches and six stop decisions. All 334 calls completed within 200 ms. Across all policies the searches had p95 120.28 ms and maximum 171.43 ms. **Sequence alone** made 94 searches across the two budgets, with median 89.55 ms on the ordinary layouts, pooled p95 119.92 ms and pooled maximum 153.12 ms. The ordinary Sequence p95 was 113.79 ms. No joint success rates are pooled across budgets.

Timing includes the posterior update, proposal generation, contact solves, CPU neural inference and trace construction. It excludes startup, camera processing and robot execution. The host used an RTX 4090 for rendering and six CPU workers for online contact batches. These measurements describe one machine and a bounded candidate count. They provide no hard deadline guarantee. Of 3,143,400 online solver ticks, two failed the convergence check, with peak residual 0.00674. All 1,272 expected body poses were recovered from 424 camera views. The offline searches and training are timed separately from online control.

## Verification and collection

Use Python 3.12, the [world requirements](../requirements-world.txt), PyTorch 2.11.0, a C++17 g++ compiler and the previous reference archives. The audit checks the data fingerprints and scores, reconstructs the input poses from RGB-D and regenerates every decision using only the previous commands and their measured aggregate impulses. Wall times refer to capture. Branching and solver counts may differ across hosts.

```powershell
python -m unittest discover -s tests
python -m sequence_lab.replay reference/sequence
python -m tools.sequence_replay reference/sequence
```

See the [offline](SEQUENCE_OFFLINE.md#reproduce) and [training](SEQUENCE_LONG.md#reproduction) reports for independent reproduction commands. To collect new trials, set ISAAC_SIM_ROOT and supply local Panda assets as in [V36](REACH.md). The launcher refuses existing capture directories. Use a fresh destination.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = "$PWD/runs/sequence-new"
foreach ($block in 'robot','confirm','extended') {
    foreach ($split in 'low','high') {
        $extra = @()
        if ($block -ne 'robot') { $extra += "--$block" }
        if ($split -eq 'low') { $extra += '--studio' }
        & $kit -B -u "$PWD/sequence_franka.py" --out "$dest/$block/$split" --model "$PWD/reference/reach/learning/weights.npz" --split $split --renders 6 @extra
    }
}
python -m sequence_lab.score $dest --publish
python -m sequence_lab.replay $dest
python -m tools.sequence_replay $dest
& $kit -B -u "$PWD/sequence_demo.py" --out "$dest/film" --model "$dest/robot/low/sequence-004.npz"
python -m tools.sequence_video $dest "$dest/robot/low" "$dest/film" --extended "$dest/extended/low"
```

Video composition uses FFmpeg with libx264 and Segoe UI or DejaVu fonts. The repository includes the scored traces, the separate film telemetry and the encoded films. Studio JPEG intermediates are regenerated by the capture commands.
