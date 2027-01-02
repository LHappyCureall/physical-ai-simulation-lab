# V176 · Six recordings from Isaac Sim

[Watch the paired films](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#film) · [Short-push comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#priority) · [Results](REGAIN_RESULTS.md)

| Clip | What to watch |
|---|---|
| [High 007](../reference/regain/film-side.mp4) | The fourth push matches a lateral proposal. V176 passed with 5.30 mm goal error. |
| [West 008](../reference/regain/film-topup.mp4) | The controller considered the short proposal after braking and chose another contact. |
| [West 018](../reference/regain/film-gain.mp4) | A gained pass with 9.42 mm final error. |
| [High 006](../reference/regain/film-loss.mp4) | Both policies missed. V176 ended farther away. No V172 pass became a V176 failure on this panel. |
| [Studio](../reference/regain/film-studio.mp4) | Isaac Sim side-camera recordings of the first V176 trial in each family. |
| [Fourth-push priority](../web/v176-priority.mp4) | Separate short-push intervention. West 008 and East 001, first repetition of each. |

The camera panels replay measured RGB frames. During visual feedback only the retained object pixels are available. The overhead diagrams use recorded rigid transforms, tool positions and goal coordinates. The first four comparisons align elapsed simulation time and hold the last pose of a shorter trial. The separate intervention film plays at half speed. All evaluation data remain available, including unsuccessful cases.

## Verify the films

Use the analysis environment with FFmpeg and libx264 on the path. The scripts check recorded actions, camera timing, trajectories, video hashes and decoded frame counts.

```powershell
python -B -m tools.regain_video reference/regain --select
python -B -m tools.regain_video reference/regain --verify
python -B -m tools.regain_priority
python -B -m tools.regain_priority_video
python -B -m tools.regain_site
```

The [primary film index](../reference/regain/film-index.json) contains the selected cases and frame clocks. The [supplementary index](../reference/regain/priority/movie.json) records the source audit and every playback tick. The supplementary mechanism study reuses the original V176 recordings as starting conditions and checks every prior physical sample. To repeat it in a separate folder after installing Isaac Sim, run the following from the repository root.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/short176'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($scene in @(python -B -m tools.regain_priority --schedule)) {
    & $sim -B -u regain_priority.py --model $model --renders 6 --split $scene --out "$root/$scene"
    if ($LASTEXITCODE) { throw $scene }
}
python -B -m tools.regain_priority --root $root --publish
```
