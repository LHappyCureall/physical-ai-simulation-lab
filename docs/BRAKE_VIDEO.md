# V144 · Watch the arm react to a visual warning

[Seven films](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html#film) · [Independent results](BRAKE_RESULTS.md) · [Controller](BRAKE_CONTROL.md)

[![A visual warning during the second push on East 020](../reference/brake/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film)

## Three selected comparisons

V140 is on the left and V144 on the right. Both continuations start with the same measured probe. A pass requires a final error no larger than 10 mm and peak drift no larger than 20 mm at every tick.

| Replay | Layout | V140 final / peak, mm | V144 final / peak, mm |
|---|---|---:|---:|
| [Active brake](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film) · [MP4](../reference/brake/peak-pair.mp4) · [Receipt](../reference/brake/peak-pair.json) | East 020 | 16.40 / 16.57 | 15.09 / 17.39 |
| [V144 gain](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=action#film) · [MP4](../reference/brake/action-pair.mp4) · [Receipt](../reference/brake/action-pair.json) | High 016 | 12.08 / 18.15 | 4.88 / 17.24 |
| [V144 loss](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=regression#film) · [MP4](../reference/brake/regression-pair.mp4) · [Receipt](../reference/brake/regression-pair.json) | West 016 | 8.13 / 18.43 | 16.36 / 17.93 |

**East 020.** At [tick 989](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?contact=east-20-2#drift), the monitor forecast 20.25 mm and requested 2.64 mm less forward travel than the inherited visual servo. The rate limiter determines how much the arm can realize. A second brake on [push four](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?contact=east-20-4#drift) cut the request by 1.59 mm. Recovery pricing changed the next proposed contact both times. V144 kept the neighbors inside the limit and missed the goal. The observed drift cannot tell us whether the same trajectory would have breached without the brake.

**High 016.** Both arms moved the red neighbor on push two. V144 had 34.33 mm left after push four and closed the gap on push five. V140 went from 11.49 to 12.08 mm on its last stroke.

**West 016.** V144 moved the red neighbor on push three while target error stayed at 34.93 mm. With two pushes left the target finished short. V140 spent that push on the target and passed. Neither this example nor High 016 received an additional brake request.

The [selector](../brake_render.py) checks every layout. The brake film prioritizes an effective trim followed by a change in the next proposal, then a larger trim and greater underprediction of peak drift. The other films require opposite outcomes. They prioritize a change in first command after reverting the return price or removing the risk charge, then the largest between-policy change in start or endpoint and the largest peak underestimate. See the receipts for the focus push and exact times.

The main views are Isaac Sim renderings of the measured arm joints and body transforms. Rendering advances zero physics steps. The camera insets use actual RGB-D exposure records. Both arms follow the same 240 Hz clock at 30 fps with fourfold slowdown around the selected approach and pauses at key events. Shorter runs hold their last frame. The live panel shows the latest monitor output available at the displayed tick. The lower traces track accumulated peak drift and current target error.

## Four studio recordings

[Low 000](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=low#film) · [MP4](../reference/brake/low-pair.mp4)  /  [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=high#film) · [MP4](../reference/brake/high-pair.mp4)  /  [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=west#film) · [MP4](../reference/brake/west-pair.mp4)  /  [East 000](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=east#film) · [MP4](../reference/brake/east-pair.mp4)

These clips always show case 000. The V144 studio view was recorded at 15 fps during execution. The paired V140 trace comes from the other continuation. These four recordings show monitoring without an alarm. Low and West passed only with V144, East passed with both controllers, and High failed with both. Use the [full panel](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html#trials) to assess success rates.

## Verify and reproduce

Using the [analysis environment](BRAKE_CONTROL.md), run the following to check the three comparison recordings against the source archives and the selected timeline.

```powershell
$root = 'reference/brake'
python -B -m tools.brake_replay_video $root --verify
python -B brake_render.py $root --direction peak --select
```

For new renders use a fresh output directory and FFmpeg with libx264. The source state and comparison rules are fixed. Renderer and encoder versions can affect pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$work = 'runs/v144-comparisons'
foreach ($direction in 'peak','gain','loss') {
    & $sim -B -u brake_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE) { throw "Render failed for $direction" }
    python -B -m tools.brake_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE) { throw "Encode failed for $direction" }
}
python -B -m tools.brake_replay_video $root --out "$work/video" --verify
```

The raw studio JPEGs stay in local recording directories. To create fresh studio footage, run the [paired panel with `--studio`](BRAKE_CONTROL.md#rerun-in-isaac-sim) under `$dest` and encode it before cleaning local frames.

```powershell
foreach ($family in 'low','high','west','east') {
    python -B -m tools.brake_video $dest $family
}
```
