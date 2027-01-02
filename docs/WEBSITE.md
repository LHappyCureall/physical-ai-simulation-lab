# Maintaining the English site

[Site source](../web/) · [Reuse](REUSE.md) · [Contributing](../CONTRIBUTING.md)

The site is static. Open `web/index.html` locally or serve the directory with `python -m http.server 8000 --bind 127.0.0.1 --directory web`. No third-party scripts, build system or analytics are required.

## V176 evidence

[Can Franka recover after braking?](../web/regain.html) · [Exporter](../tools/regain_site.py) · [Protocol](REGAIN_CONTROL.md) · [Video sources](REGAIN_VIDEO.md)

Run `python -B -m tools.regain_site` to compare the public data with the local release. The exporter checks the source hashes, controller outcomes, film selections and all 108 sets of matching probes. On first publication, generate the films before adding `--publish` to the exporter. The recovery view distinguishes a request from a screened candidate and from an executed contact. A link such as `regain.html?layout=high-7&push=4&compare=v172#trials` opens the corresponding trial. The separate priority test uses `regain.html#priority` and `tools.regain_priority_video`. Its two starting states do not enter the paired scores again.

## V172 evidence

[When should Franka brake?](../web/pulse.html) · [Exporter](../tools/pulse_site.py) · [Evaluation](PULSE_CONTROL.md) · [Recordings](PULSE_VIDEO.md)

Use `python -B -m tools.pulse_site` to compare the interactive data with the published archives. At `pulse.html#braking` the slider shows a fixed feedback intervention. Compare the original and speed-limited paths at each physics tick. The camera panel below compares fresh exposures on equal budgets. At `pulse.html#trials` switch the left panel between V148 and V168. The right side shows V172 on the same probe. The independent [review package](../examples/v172-review.zip) recounts the three success rates from recorded distances.

## V168 evidence

[Looking beyond one contact](../web/carry.html) · [Exporter](../tools/carry_site.py) · [Protocol](CARRY_CONTROL.md) · [Video guide](CARRY_VIDEO.md)

Run `python -B -m tools.carry_site` to verify the interactive data against the physical recordings. Open `carry.html#forks` for the three return components and `carry.html#results` to inspect each extreme event. The trial viewer can jump to reconstructed poses and extra axis adjustments. The page shares `choice.css` with prior studies. The [offline review](../examples/v168-review.zip) checks paired outcomes and repeated substitutions independently.

## V164 evidence

[Repeated interventions](../web/evidence.html) · [Exporter](../tools/evidence_site.py) · [Protocol](EVIDENCE_CONTROL.md) · [Video guide](EVIDENCE_VIDEO.md)

Run `python -B -m tools.evidence_site` to compare the website data to the reference recordings. Open `evidence.html#forks` to switch repetitions or `evidence.html#impact` to compare different actions on the same two-push history. The trial viewer marks the additional RGB-D exposures and lets the reader jump directly to them. The page shares the styling in `choice.css` with V160. The [offline review](../examples/v164-review.zip) can recount successes, timing and event triggers independently.

## V160 evidence

[Choosing the third push](../web/choice.html) · [Exporter](../tools/choice_site.py) · [Trial protocol](CHOICE_CONTROL.md) · [Films](CHOICE_VIDEO.md)

Use `python -B -m tools.choice_site` to verify the published data. The exporter reads physical interventions, the V158 actor, sensor and rotation results, and physical replays of changed choices. Open `choice.html#impact` for matched action replays or `choice.html?scene=west#routes` for a particular stream. The portable review comes from `python -B -m tools.choice_review --build reference/choice`. Both the public and local site use the same files.

## V156 evidence

[Trusting a learned push](../web/steady.html) · [Exporter](../tools/steady_site.py) · [Trial protocol](STEADY_CONTROL.md) · [Films](STEADY_VIDEO.md)

Run `python -B -m tools.steady_site` to compare the public data with the paired records, scene choices and counterfactual branches. Use `?fork=high-8-3#forks` for the third-push decision in archived High 008, `?scene=high#routes` to review the high-friction policy sequence, or `?layout=high-8&push=2#trials` for a primary test. Append `--publish` to build the data file in an unused location. The portable review is built independently with `python -B -m tools.steady_review --build reference/steady`.

## V152 evidence

[Learning from contact](../web/belief.html) · [Exporter](../tools/belief_site.py) · [Trial protocol](BELIEF_CONTROL.md) · [Films](BELIEF_VIDEO.md)

Run `python -B -m tools.belief_site` to verify the data behind the branch curves, independent pairs, camera estimates and four-step results. The page opens directly from disk. Links can specify `?fork=high-4#forks` for a recorded historical source or `?layout=high-1&push=3#trials` for an independent test. Only listed branch IDs exist. The exporter writes a missing data file with `--publish`. Build the portable recount separately using `python -B -m tools.belief_review --build reference/belief` when the ZIP destination is unused.

## V148 evidence

[Replaying contact](../web/repeat.html) · [Exporter](../tools/repeat_site.py) · [Trial protocol](REPEAT_CONTROL.md) · [Films](REPEAT_VIDEO.md)

Run `python -B -m tools.repeat_site` to verify the static diagrams. The build reads archived poses, intervention logs, matched forecast scores and the recorded film index. The HTML needs no runtime server. Use `--publish` only in a fresh checkout without the generated data file. The ZIP can be generated separately with `python -B -m tools.repeat_review --build reference/repeat` when the destination is unused.

## V144 evidence

[Braking at contact](../web/brake.html) · [Exporter](../tools/brake_site.py) · [Physical branches](BRAKE_BRANCHES.md) · [Films](BRAKE_VIDEO.md)

After the [independent replay and promotion check](BRAKE_CONTROL.md), run `python -B -m tools.brake_site` from the checkout. This verifies event times against servo measurements, checks branch endpoints and builds the portable ZIP, comparison data, on-demand camera files and seven pairs of videos and posters.

- `brake.html?film=peak#film` opens the brake comparison.
- `brake.html#drift` selects a stroke. Scrub through individual exposures or select **Next brake**.
- `brake.html?fork=east-17#forks` compares three physical continuations from East 017.
- `brake.html#updates` ranks complete forecasts by the effect of their first visual refresh.
- `brake.html#checks` shows the decision and separate controls.

## V140 evidence

[From contact to lift](../web/phase.html) · [Data exporter](../tools/phase_site.py) · [Film production](PHASE_VIDEO.md)

After verifying the [V140 experiment](PHASE_CONTROL.md), run `python -B -m tools.phase_site` from the repository root. This refreshes the offline review ZIP, the main comparison index and the four on-demand camera files. It also copies seven films and posters. The exporter checks predicted and measured positions, phase boundaries, all recorded peaks, camera counts and the link from each comparison film to its original approach.

- `phase.html?film=peak#film` replays the largest underestimate of stroke drift.
- `phase.html?contact=low-0-2&moment=3#drift` selects the second push of Low 000 at lift end. Moments 0–4 correspond to five predicted poses.
- `phase.html?layout=low-0&push=2#vision` opens camera and feedback data.
- `phase.html#rotation` compares matched open-loop and refreshed forecasts. `phase.html#checks` gives the release criteria and physical controls.

## V136 evidence

[Open the experiment](../web/pivot.html) · [Data exporter](../tools/pivot_site.py) · [Video production](PIVOT_VIDEO.md)

Run `python -B -m tools.pivot_site` from the repository root after the [physical study](PIVOT_CONTROL.md). It rebuilds the review ZIP, the 24 three-way comparisons, one index of 108 independent pairs and four RGB-D files that load on demand. It also copies the seven recordings and posters. No training or simulation runs in the browser.

- `pivot.html?film=branch#film` opens the historical development recording. `?fork=low-16#branches` selects that same restored start.
- `pivot.html?film=regression#film` loads a paired loss. Select *Inspect the trial* to examine the chosen approach, including pose recovery and alternative contacts.
- `pivot.html?layout=high-0&push=3#trials` selects a new test layout. The historical and independent selectors refer to different datasets.
- `pivot.html#rotation` separates refreshed errors from four-step open loop. `pivot.html#checks` shows the policy selection criteria.

## V132 evidence

Open [Seeing past the arm](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film) to compare two camera views and the resulting control requests. [All 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#trials) link back to their raw trajectories. The two cameras use different intrinsics. The inspector reports optical depth in millimeters with zero reserved for missing returns. The original floating point arrays stay in the source NPZ files.

After the [physical review](FOCUS_CONTROL.md) and [seven films](FOCUS_VIDEO.md), run `python -B -m tools.focus_site`. The exporter writes the [offline review](../examples/v132-review.zip), the study data and a separate RGB-D script per family. The browser loads a family's images when a visitor opens one of its recorded checks. Depth decoding uses the browser's DecompressionStream API. The gallery works directly from the local web directory.

Run `python -I -S -B examples/v132-review.zip` and `python -B -m tools.community_check`. Check both sensor channels, a restored target, a missing pose, a feedback sample and the four prediction horizons. The video buttons should switch the trial and push beneath the film. A trial link such as `?layout=low-0&push=2#trials` opens the corresponding pair.

## V128 evidence

The [descent study](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html) opens on a recorded pair. [Rotate the archived collision](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#sweep) or jump to the [RGB-D inspector](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#vision). Select a contact and compare the gaps before motion with the gaps estimated at the camera check. **Prior** indicates a pose carried over from the last observation. The [offset scan](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#boundary) uses 21 actual simulated approaches at a historical start. The [margin slider](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#shadow) uses the baseline trajectories in `shadow.json`. Run `python -B -m descent_lab.shadow` to verify the recorded outcomes. The [withdrawal test](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retreat#film) fixes one initial approach to exercise a recovery. It has a separate record and never enters the paired scores.

After [reproducing the study](DESCENT_CONTROL.md), run `python -B -m tools.descent_site` from the repository root. This exports the V128 offline review, compact decision data, the camera payload and eight videos with posters. Each video on the site is a byte copy of its counterpart under `reference/descent`. The browser loads `descent-frames.js` on the first camera check. Color previews use JPEG and depth previews use compressed millimeters decoded by the browser. Use the raw recordings for measurement.

Run `python -I -S -B examples/v128-review.zip --csv runs/review128.csv` with a fresh output path and `python -B -m tools.community_check`. For a browser check, open a deep link with `?film=retreat#film`, switch to a paired video, then try color, depth, a partially visible scene and an alternate candidate. Check the trial selector at phone width. See [the scoring report](DESCENT_RESULTS.md) for the split and the limits of fixed-set reranking.

## V124 evidence

The [V124 browser](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html) links each film to a recorded decision. The slow-motion film also links to the descent that preceded the fourth push. Select **Next alarm** and compare the fee removal with the actor removal. The dashed tool path is a change in ranking on the recorded feasible set. Its outcome is unknown. The **Training** panel shows two measured continuations from each of 40 restored starts. Select **Next comparison** to compare the two physical outcomes. **Validation** uses a separate set of layouts.

Run `python -m tools.guard_site` after the [reports](GUARD_CONTROL.md#reproduction) and [film export](GUARD_VIDEO.md). The command creates the offline review ZIP, study data and eight video and poster pairs. In **Push and lift**, inspect High 001 from approach through settling. Tick 2107 is the first drift breach, tick 2119 is the first tilt of at least 45° and tick 2149 marks the start of the horizontal push. Test all three axes of angular momentum and the tilt estimates. Check the grid, early actions and branch controls on narrow screens. The site shares base styles with V96, V100 and V120.

## V120 evidence

The [V120 study](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html) connects training and independent operation. Under **Training** select a historical layout to compare four physical runs and see which pair went into learning. Under **Decisions** find a two-push plan and compare the planned next stroke to the command issued after another observation. Select each body and axis in the angular momentum plot. The orbital component uses a fixed origin at the target center at its peak angular speed.

Run `python -m tools.finale_site` after [reproducing the reports](FINALE_CONTROL.md#reproduction) and [films](FINALE_VIDEO.md). This exports the offline review ZIP, the study data, posters and seven clips. Verify the links, try the three axes and check the layout selector on both desktop and mobile.

## V116 evidence

Open the [V116 study](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#trials). Select **Find an early contact** to see an executed recovery and its forecast. Under **Lift guard** move the time slider across the release boundary or jump to a changed camera request. The traces align at each arm’s own lift. Under **Signed angular momentum** compare the combined prediction with the negative, unresolved and positive hypotheses. The measured series excludes repeated boundary samples. In **Open-loop accuracy**, choose an outlier to compare its four errors to the model’s estimated radii.

After [reproduction](RESERVE_CONTROL.md#reproduction) and [film export](RESERVE_VIDEO.md), run `python -m tools.reserve_site`. This rebuilds the review ZIP, site data and seven film and poster pairs. Check every film on the deployed site. Test all 108 layouts, including short trials, phase transitions, direction switches and the mobile grid.

## V112 evidence

Open the [V112 explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials). Choose **Next recovery** to see distance and peak drift around a short contact, or **Find extra candidates** to inspect the feasibility reserve. The momentum panel follows the slider. The measured curve only uses samples inside the recorded stroke. Under **Restarts**, the first eight entries correspond to prior V108 safety stops, including one without a verified retry. The second set covers 24 pairs used for learning.

After [reproduction](RESCUE_CONTROL.md#reproduction) and [film export](RESCUE_VIDEO.md), run `python -m tools.rescue_site`. This rebuilds the review ZIP, data file and seven film and poster pairs. Test the site at desktop and mobile widths. Check the stopped searches, the links from each restart to V108 and the four-step cases. The explorer shares scripts and styles with V96–V108.

## V108 evidence

Open the [V108 explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#trials). Use **Find a fallback** and **Find a learned push** to compare second decisions. Select **No verified trajectory** to examine the eight searches that stopped short. **Find a collision** selects a measured contact and highlights its estimated and measured timing. The rotation tables distinguish open-loop drift from a fresh forecast at each subsequent camera observation. In **Restarts**, one menu selects either the historical learning pairs or the independent fallback comparisons. Only the latter link back to a primary V108 trial.

After [reproduction](ANCHOR_CONTROL.md#reproduction) and [film export](ANCHOR_VIDEO.md), run `python -m tools.anchor_site` from the repository root. It checks layout identities, builds the portable review and exports the evidence, videos and posters into `web`. Check all six films, the 108 layouts including any stopped searches, and the narrow-screen layout. Recheck V104 when changing `tools/vector_site.py`, `web/pair-view.js`, or the shared stylesheets.

## V104 evidence

Open the [V104 explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#trials) and select **Learned contact executed**. Each layout shows the recorded target paths, the generated post-probe strokes and the issued command. The ranking controls apply to a fixed pool. The five physical ablations below the viewer use separate executions. The restart menu includes 24 training and 12 held-out contrasts.

After [reproduction](VECTOR_CONTROL.md#reproduction) and [film export](VECTOR_VIDEO.md), run `python -m tools.vector_site`. This builds the offline review, exports the per-layout action evidence and copies six films and posters. Test `web/vector.html` with JavaScript enabled, including the case links, blank search states and narrow layouts. The V96, V100 and V104 viewers share `web/pair-view.js` and `web/lateral.css`. V104 also uses `web/tandem.css`.

## V100 evidence

In the [V100 explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#trials), choose **Second command changed** to inspect the effect of ranking within a verified pool. The **Second push** menu compares predicted terminal errors and drift with actual measurements for the executed action. **Try the other contact** switches between 32 training pairs and 12 held-out physical restarts. Each population is counted separately.

After [verification](TANDEM_CONTROL.md#reproduction) and [video export](TANDEM_VIDEO.md), run `python -m tools.tandem_site`. The command creates the [standalone review](../examples/v100-review.zip), rebuilds `web/tandem-data.js` and copies the six films and posters. The V96 and V100 pages share `web/pair-view.js` and `web/lateral.css`. Check both pages after changes to the paired viewer.

## V96 evidence

Open [Low 001 at push four](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?layout=low-1&push=4&term=base#trials). Move the slider to compare signed lateral errors on the two trajectories. The bars below the decision table compare absolute errors before and after the contact with the physical and learned forecasts. The **Directional contact** filter finds first commands from the new proposal generator. **Link to this push** preserves the chosen layout, push and scoring term in the URL.

After the [full audit](LATERAL_CONTROL.md#reproduction) and [film export](LATERAL_VIDEO.md), run `python -m tools.lateral_site` from the repository root. This packages the [offline recount](../examples/v96-review.zip), exports the data to `web/lateral-data.js` and copies six MP4 files with posters. The ZIP covers 276 executions. Run `python -S examples/v96-review.zip` to verify the stored counts.

## V92 evidence

The [V92 explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#trials) compares two runs per layout. Use **Find** to cycle through changes in the selected action. **Link to this push** saves the layout, push and cost comparison in a URL. For example, inspect the two largest four-step errors in [West 026](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?layout=west-26&push=5&term=noworld#trials) and [East 021](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?layout=east-21&push=5&term=noworld#trials). Costs are in millimeters. The two physical paths stay fixed as the cost display changes. The [physical restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#forks) are separate executions.

After the [full audit](RELAY_CONTROL.md#reproduction) and [film export](RELAY_VIDEO.md), run `python -m tools.relay_site` from the repository root. This writes `web/relay-data.js`, copies six videos and posters and packages `examples/v92-review.zip`. Run `python -S examples/v92-review.zip` to recount the primary and ablation panels.

## V88 evidence

The [V88 atlas](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#atlas88) shows 108 paired starts. Switch between paired outcome, online drift risk, offline contact probability and first breach. Select a square to inspect one decision. **Separate retry** shows the result of a single additional search at a recorded stop. The diagram always shows the primary run. The two featured films show [a V88 win](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=action#recovery) and [a V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=regression#recovery).

Follow [the reproduction guide](RECOVERY_REPRODUCE.md) including the promotion receipt, offline contact predictions, retry test and [six films](RECOVERY_VIDEO.md). Run `python -m tools.recovery_site` to export `web/recovery-data.js`, the videos and their posters and `examples/v88-review.zip`. Check the review package using `python -S examples/v88-review.zip`. Keep the preceding studies accessible through their existing page links.

## V84 evidence

The [V84 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#bound) is a separate static page. Try **First drift breach** to inspect the first violation in a V84 run. It reports the physics tick, arm phase and maximum first-action prediction over the verified hypotheses. Drag the slider back by one action to see the preceding state. **V82 changed the push** compares the same candidate set with the V78 model substituted. Only the recorded choice ran in the main trial.

Follow [the reproduction guide](BOUND_REPRODUCE.md) including the 48 additional [range measurements](BOUND_CONTROL.md#physical-range-test) and [six annotated films](BOUND_VIDEO.md). Run `python -m tools.bound_site` from the repository root. It exports `web/bound-data.js`, copies the six movies and their posters and builds `examples/v84-review.zip`. Use `python examples/v84-review.zip` for the standard Python check. The two featured outcomes can be opened directly using [V84 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=action#bound) and [V46 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=regression#bound).

## V80 evidence

The [V80 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) links the recorded command to the other plans that passed verification. Use **Model changed the push** to find a different first command. The dashed arrow shows a new ranking on the recorded candidate set. The restart explorer farther down shows both executed branches from each of 20 training states. The hero uses High 000 and Low 000 from V80.

[Film selection](DRIVE_VIDEO.md) covers four studio trials and two outcome-selected replays. The [V80 win](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#drive) and [V46 win](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#drive) links should change the layout, film and download target together. Previous sections use their own hash fragments.

After [running the audits](DRIVE_REPRODUCE.md), run `python -m tools.drive_site` to update `web/drive-data.js`, the films and the ZIP. Use `python -S examples/v80-review.zip` to check the bundle. On the capture host, `python -m tools.drive_site --studio` encodes the two hero clips from the original frame folders with FFmpeg.

## V76 evidence

The [V76 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage) shows what the planner expected after a single action and which approaches remained on the next RGB-D observation. Use **Push 3 access** or **Push 4 access**. The angle rows and lateral offsets are local to each pose. Amber borders identify disagreements. Selecting an alternative hides the measured grid. **Show frozen guide** only changes the cyan path, leaving the recorded V76 decision and contact checks unchanged.

[Film selection](STAGE_VIDEO.md) covers four studio trials and two outcome-selected replays. [V76 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#stage) and [V46 wins](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#stage) should select the corresponding recorded layout as well as the video and download link. The V72 viewer retains its independent controls.

After [verifying the trial archives](STAGE_REPRODUCE.md), run `python -m tools.stage_site` to build the review ZIP, export `web/stage-data.js` and copy the six annotated films and posters. Use `python -S examples/v76-review.zip` from the repository root to verify the offline report. The two optional hero encodes use `python -m tools.stage_site --studio` on the capture host with FFmpeg and the original JPEG frames. Existing MP4s are included for readers without Isaac Sim.

## V72 evidence

The [V72 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#cycle) separates online planning from open-loop prediction. Select **Four-step forecasts** and scrub the recorded actions. **Show frozen guide** switches only the cyan prediction for the selected plan. The table below holds the first observation fixed and reports errors under the whole executed command sequence. The two views can differ from the second predicted step onward.

The [film guide](CYCLE_VIDEO.md) documents all six clips. High 000 was the previous hero clip and Low 000 opens the V72 benchmark. The toggles must change the video, download link and caption together. Low 000 shows a miss of 24.76 mm. The 16 replay pairs are separate development layouts. The [gain](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#cycle) and [loss](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#cycle) links must select the corresponding layout, without changing the older V68 controls.

Use `python -m tools.cycle_site --studio` to encode the two unannotated hero clips from the capture folders on the host. After the [scoring and video checks](CYCLE_REPRODUCE.md), run `python -m tools.cycle_site` to export the viewer, copy the films and create the standard-library review archive. Verify the ZIP with `python -S examples/v72-review.zip`. The HTML summary and static captions should agree with the measured data.

## V68 evidence

The [V68 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork) adds two different ways to inspect a fourth push. The decision viewer overlays a cyan forecast for a feasible plan on the measured motion. The replay below it uses two physical executions from the same saved state. The annotations and [video guide](FORK_VIDEO.md) distinguish the four original camera recordings from the two paired replays.

Use `python -m tools.fork_site --studio` on the capture host to encode both hero clips. After the [audits](FORK_REPRODUCE.md) and films are ready, run `python -m tools.fork_site`. This checks the trajectories, exports `web/fork-data.js`, builds `examples/v68-review.zip` and copies the annotated films.

On Low 000 the final V68 error is 8.65 mm. Use **Fourth-push branches** to inspect a different candidate. The white measured path must stay unchanged. In **Two attempts from one saved state**, check that 13 pairs are available, playback can pause and both targets return to the same starting pose at zero seconds. Low 003 should finish with 13.40 mm and 16.24 mm error. Direct links use `?film=action#fork` or `?film=regression#fork`. The earlier V64 player retains independent links at `#clearance`.

## V64 evidence

The archived hero clips show unannotated V64 side-camera footage from Low 000 and High 000. The [V64 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#clearance) links four camera recordings and two recorded-state comparisons to the 108 primary layouts. See the [film notes](CLEARANCE_VIDEO.md) and [reproduction guide](CLEARANCE_REPRODUCE.md).

Run `python -m tools.clearance_site --studio` on the capture machine to encode the two raw clips. With the physical scores, decision replay, offline viewer and all six annotated films in place, run `python -m tools.clearance_site` to check outcomes against the checkpoints, export `web/clearance-data.js`, package the review ZIP and copy the annotated movies.

Check the opening clearance of 15.76 mm and final error of 7.96 mm in Low 000. Advancing beyond the last push should keep the final state visible. The revised-probe control should show the gap before and after the change. Selecting a comparison film must also select its source layout. Check the independent V60 and V56 controls below it.

## V60 evidence

The archived V60 hero clips show the original Low 000 and High 000 side camera. The [V60 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget) pairs four annotated camera recordings with two outcome-selected state replays. See the [film notes](BUDGET_VIDEO.md) and [reproduction guide](BUDGET_REPRODUCE.md). Run `python -m tools.budget_site --studio` on the capture host to encode the hero footage. After the score audit, replay and comparison films, run `python -m tools.budget_site` to verify labels, export `web/budget-data.js`, assemble the offline ZIP and copy the films.

Check that all four families have 27 options. In Low 000 the fourth and fifth V60 errors are 16.58 and 11.22 mm. In East 000 the two-push outcome stays visible at push five. The selected film also loads its pair. The shared viewer in `web/terminal.js` should leave the earlier V56 controls independent.

## V56 evidence

The archived V56 films include two original camera captures and two recorded-state replays selected by outcome. See the [film notes](TERMINAL_VIDEO.md) and [reproduction guide](TERMINAL_REPRODUCE.md). Rebuild the raw clips with `python -m tools.terminal_site --studio` on the capture host. Run `python -m tools.terminal_site` after auditing all 256 main and ablation trials. The script checks final metrics, exports checkpoint geometry to `web/scenes.js`, packages the review ZIP, and copies the two comparative films.

Check Low 000 at pushes four and five. The target error for V56 should change from 10.89 to 3.82 mm. Selecting a film also selects its layout. On High 012 the challenger misses the goal. The V52 viewer retains its original `#results` permalink and V56 uses `#terminal`.

## Earlier evidence

The older `low.mp4` and `high.mp4` clips are from the V48 studio camera on the first held-out layout in each friction group. See [V48](RETURN.md) for the corresponding annotated films. The source sequence runs at 15 frames per simulated second. After a fresh capture, use the matching `frames/00072.jpg` as the poster. Encode each numbered JPEG sequence with the following settings in the capture directory, substituting the group name for the output.

```sh
ffmpeg -framerate 15 -i frames/%05d.jpg -an -vcodec libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart high.mp4
```

Regenerate `web/trials.js` from the [Franka starter](../examples/franka/README.md) with `python -m tools.site_data`. Each row contains a layout ID, then final XY error and peak neighbor motion for V46 and V48, in millimeters. The browser evaluates both inequalities at full precision. Changing the slider rescores fixed actions. It does not rerun the controller.

Before publishing, run `python -B -m tools.community_check`. Check both clips on desktop and mobile. At 21 mm the sensitivity result should be 46/104 and 34/104. Resetting should restore 46/104 and 33/104.

## Publish

GitHub Pages serves the root of the dedicated `gh-pages` branch. The branch contains the files under `web/` only. All other links point to the project on GitHub. After reviewing and pushing the source on main, publish its subtree from the repository root.

```sh
git subtree push --prefix=web origin gh-pages
```

If Git rejects a non-fast-forward update, inspect the remote history before proceeding. Check the published HTML, assets and bundle downloads after deployment.
