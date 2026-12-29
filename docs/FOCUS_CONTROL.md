# V132 · Active vision and fine steering after a shared first push

[Results](FOCUS_RESULTS.md) · [Interactive cameras](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#vision) · [Films](FOCUS_VIDEO.md) · [Trial records](../reference/focus/)

## How does Franka use the next image?

Consider the second approach. The first push has finished, the target has rotated and the paddle can blot out the red neighbor as the arm descends. The controller needs an updated pose before deciding whether to continue. The experiment separates three possible sources of error.

1. **Different physical starts.** Replay the first push on historical layouts to measure repeatability. For the new comparison, execute it once per layout and restore that same measured checkpoint in every arm. This controls which state the policies face at the second decision. It cannot improve how repeatably the robot performs the first push. See the [V129 repeats](FOCUS_PROBE.md).
2. **Registration error.** Keep three overhead exposures at that checkpoint. [Consensus](../focus_lab/view.py) accepts a group only if at least two estimates agree within 1.5 mm in XY and 5° in orientation about a common member. It uses the median position and a normalized average of sign-aligned quaternions. Otherwise it keeps the original estimate. V128 reads only the first frame.
3. **Occlusion.** The [runner](../focus_lab/arm.py) checks the approach at tick 44 of the descent. If any object lacks a pose, it reads an oblique 512 × 320 RGB-D view at the same physics tick. The new estimate can fill a missing row within 12 mm in XY of its planning pose. Existing overhead poses take priority. During pushing the extra view has a 15 Hz request limit, with displacement gates of 170 mm for the target and 55 mm for neighbors. The camera is mounted throughout. The trigger controls when its data are read and registered.

The controller observes color-segmented poses, a calibrated scan of each piece, joint readings, the goal and the accumulated simulated paddle impulse after each push. The camera system assumes known paint classes and a tabletop. Stored body states are used for resets, evaluation and illustration. Each branch starts a fresh simulator configuration and restores object transforms, velocities, robot positions, velocities and drive targets. Transient solver caches can change on reset.

## A decision and its execution

The [planner](../focus_lab/planner.py) keeps the inherited GPU shortlist, material checks, swept-volume screen, tilt veto and live withdrawal rule. The [V130 search](FOCUS_POLICY.md) skips an extra angular pass and can skip expansion to depth three after a feasible two-stroke option meets the predicted progress and drift criteria. Each feasible candidate receives one [V131 angular forecast](FOCUS_TRAINING.md) for its first command. Longer horizons are evaluated separately on identical measured commands in the [world-model audit](FOCUS_WORLD.md).

The [V130 actor](FOCUS_EFFECTS.md) applies a bounded price change to feasible queues on pushes two and three. This round is continual **offline** reinforcement learning from earlier executed branches and outcomes. Policy and forecast weights were [frozen](../reference/focus/freeze.json) before qualification. The arm updates its state and replans using new evidence during evaluation. The held-out outcomes never update the weights.

The [fine servo](../focus_lab/servo.py) wraps the earlier brake. It needs two target observations no more than 32 physics ticks apart, at least 3 mm of forward progress and a measured goal distance of at most 42 mm. A displacement gate rejects implausible jumps. It extrapolates up to 12 ticks (50 ms), capped at 9 mm. When the projected target approaches the goal it can brake early. With both neighbors visible and observed peak drift below 14 mm, it can change the lateral request by up to 1.3 mm or request up to 3 mm of additional forward travel late in a stroke. The combined request has a 10 mm norm limit. Neighbor pushes and lifting retain the earlier feedback law.

The planning clock includes candidate generation, scoring, solver work, selection, forward kinematics and approach decisions. It excludes image rendering, pose registration, the servo loop and physical execution. The post-probe observations, approach exposures and pose corrections use their recorded physics ticks. P95 uses all planning calls including stop decisions. End-to-end robot cycle time is a separate quantity.

## Fixed comparison

| Panel | Layouts per family | Policies | Use |
|---|---:|---|---|
| Qualification | 3 | V128 and V132 | Historical shape sets on new starts |
| Independent test | 27 | V128 and V132 | 108 matched starts, two continuations per start |
| Component controls | 3 | Full controller and six removals | 12 other starts, 84 continuations |

| Test family | Target, red, green shape IDs | Friction parameter | Lane rotation |
|---|---|---:|---:|
| Low | 105, 9, 10 | 0.257 | 0 |
| High | 108, 4, 2 | 0.459 | 0 |
| West | 107, 2, 4 | 0.335 | −0.11 rad |
| East | 103, 11, 54 | 0.398 | +0.11 rad |

The [schedule](../focus_lab/robot.py) checks layout independence against earlier panels. Each family changes several factors together. V128 runs first within a pair. Machine load and ordering can affect latency. The [paired diagnosis](../reference/focus/diagnosis.json) resamples 27 whole pairs within each family 4,000 times, retaining all calls on each sampled layout, to estimate the P95 difference. This interval addresses sensitivity to the sampled layouts. It does not estimate variation across machines.

| Removal | Component reverted |
|---|---|
| `nosync` | Use the first post-probe image only |
| `nofast` | Restore the earlier search and angular pass |
| `noview` | Withhold the second view |
| `noservo` | Keep the earlier servo |
| `notail` | Use the V127 rotation model |
| `nolearn` | Remove the V130 fee increment and retain V126 |

All arms have at most five pushes including the shared probe. A pass needs terminal target distance ≤10 mm and peak neighbor displacement ≤20 mm over the entire 240 Hz recording. The [decision rule](../focus_lab/criteria.py) requires at least 82 passes in 108 and a strict win over V128. Both panels must avoid added breaches and reach planning P95 below 80 ms. Qualification requires at least six passes and at least as many as V128. Retention must pass. At least 30 complete four-step windows must have a pooled mean error with a 95% upper limit below 10°. The [deployment wrapper](../focus_deploy.py) uses V46 if a required check fails. The comparison itself always runs both experimental policies.

## Where the 49 failures occurred

The [exploratory audit](../focus_lab/diagnosis.py) assigns one label per failure, giving any drift breach priority. Of 49 V132 failures, **15** crossed the neighbor limit. Of the remaining 34, **24** had a larger lateral than longitudinal component in the reset-to-goal frame. Eight fell short and two overshot with a dominant longitudinal component. In the 14 regressions alone the respective counts were four breaches, six lateral misses, two short and two long.

Among these 14 losses, the first contact start or end point to differ by more than 1 mm was on push two in three pairs, push three in eight and push four in two. One loss had no such change on the pushes both controllers made. This diagnostic compares nominal XY endpoints on shared push indices. It ignores duration, contact timing, live steering and unmatched extra pushes. A change late in the run can reflect a small deviation much earlier.

V132 changed 223 servo requests in 88 layouts relative to the inherited law applied at the same individual samples. Lateral components changed in 210. Replaying one request holds the preceding correction fixed. Only the separate physical control tests the whole trajectory with the prior servo. The next useful test is to restore the measured state **before push three** on development layouts, vary steering strength and recheck both the target and neighbor limits through the lift.

[Inspect the worst servo recovery](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?servo=worst#servoStep) at tick 1585 in Low 012. The target was still missing and the fine servo left the inherited request unchanged at that tick. Of 2,808 servo recoveries this was the only one with more than 4 mm of position error or over 30° of orientation error.

The 95% bootstrap interval for V132 minus V128 P95 was **-20.21 to -8.89 ms** across all decisions and **-34.63 to -1.75 ms** on push two. The intervals compare the two timings. Deployment uses the absolute target of less than 80 ms.

## Verify the published evidence

For a lightweight recount use the [portable instructions](FOCUS_RESULTS.md#recount-the-trials). For full replay use the [repository environment](../CONTRIBUTING.md), PyTorch, the C++17 verifier and CUDA. The original physics run used Isaac Sim 6.2.0-rc.14 on Windows. Keep the archived line endings and model files intact for the freeze check. Run the following from the repository root, with the Python environment for analysis active. Change the Sim path to your local installation.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/focus'
python -B -m unittest discover -s tests -p 'test_focus*.py'
python -B -m focus_lab.probes
python -B -m focus_lab.learn_train
python -B -m focus_lab.tail_windows
python -B -m focus_lab.tail_fit
python -B -m focus_lab.freeze
python -B -m focus_lab.promotion --gate
python -B -m focus_lab.score $root
python -B -m focus_lab.score_replay $root --workers 1
python -B -m focus_lab.learn_audit $root
python -B -m focus_lab.tail_rollout $root
python -B -m focus_lab.tail_audit --root $root
python -B -m focus_lab.diagnosis $root
python -B -m focus_lab.score_report $root
python -B -m focus_lab.promotion
python -B -m tools.focus_replay_video $root --verify
```

## Rerun in Isaac Sim

Use a new directory for every run. Run the four families serially on one GPU. Keep the published inputs for the fixed models. To inspect just one paired start add `--count 1` to the simulator command and use `python -B -m focus_lab.score $dest --block paired --split low --partial`. The complete commands below expect all cases. Kit, GPU timing and contact trajectories can vary across runs.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new132'
if (Test-Path -LiteralPath $dest) { throw 'Choose an unused destination' }
python -B -m focus_lab.freeze
if ($LASTEXITCODE) { throw 'Frozen inputs differ' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($family in 'low','high','west','east') {
        $out = "$dest/$block/$family"
        & $sim -B -u focus_franka.py $block --out $out --split $family --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$out/complete.txt" -Raw).Trim() -ne 'OK') { throw "Check $out" }
    }
    if ($block -eq 'gate') {
        python -B -m focus_lab.promotion --root $dest --gate --publish
        if ($LASTEXITCODE) { throw 'Incomplete qualification' }
    }
}
python -B -m focus_lab.score $dest --publish
python -B -m focus_lab.score_replay $dest --workers 1 --publish
python -B -m focus_lab.learn_audit $dest --publish
python -B -m focus_lab.tail_rollout $dest --publish
python -B -m focus_lab.tail_audit --root $dest --publish
python -B -m focus_lab.diagnosis $dest --publish
python -B -m focus_lab.score_report $dest
```

To check the published default on one qualification layout, run `python -B focus_deploy.py --sim $sim --split low --out runs/selected132` with a fresh output directory. That run is excluded from the 108 pairs.
