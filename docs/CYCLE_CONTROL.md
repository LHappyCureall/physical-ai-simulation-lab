# V72 · What happens inside one Franka decision?

[Controller](../cycle_lab/planner.py) · [Proposals](../cycle_lab/library.py) · [CUDA screen](../cycle_lab/search.py) · [World model](CYCLE_WORLD.md) · [Results](CYCLE_RESULTS.md)

## From a camera measurement to a push

**Measure.** A reset gives each controller its own image and depth buffer. The scanned tile footprints and estimated poses define the workspace. A guarded probe is part of the five-stroke budget. Integrated hand impulses and target pushes update a material posterior. The planner can stop early when the target is sufficiently close or a neighbor has already left the permitted area. Feedback during a stroke runs at 7.5 or 15 Hz when selected. The recovered pose and force integral inform the next decision.

**Transfer an executed action.** For each [restored V71 branch](CYCLE_BRANCH.md), keep the actual fourth stroke when it contacts the target and the continuation respects the drift bound. This leaves 27 examples, including misses. Rank them in a goal-relative frame by current target distance, closest neighbor location, accumulated drift and friction. Reward and paired return advantage adjust the ranking. Transport the heading, offset and normalized travel to the new goal frame. Find contact again against the new footprint, require a clear approach and screen each stroke geometrically. At most eight examples join the usual rays on either of the last two pushes. The score audit regenerates the proposals and counts exact command matches. Another generator could have proposed the same command.

**Screen in parallel.** Each target ray is scored over five displacement responses and two neighbor centers using a batched PyTorch CUDA calculation. The cost mixes mean and worst predicted miss, swept-path clearance and lever offset. The host waits for the score vector before selection. Keep a spread of directions, two high-ranked library proposals when available and a separate quota of up to five obstacle actions. At most 23 target proposals enter the next level on a multi-step search and 33 on a single-step search. Local refinements can add commands later. Counts in the GPU log refer to that first layer.

**Verify and plan.** A CPU native implicit solver expands bounded contact sequences with the earlier neural corrections. It checks shortlisted trajectories against multiple material hypotheses. A capped search keeps up to 15 child commands at depth two and eight at depth three. It reviews at most two, two and one candidates at successive depths or four on a single-step finish. A cut after depth three preserves online latency. A four-push forecast is evaluated separately on issued actions. All high-fidelity drift checks survive rescoring.

**Rerank and execute.** The [recurrent contact model](CYCLE_WORLD.md) corrects every finalist in one CPU batch. The [value and policy network](CYCLE_LEARNING.md) sees these revised paths. Another cost adds 0.66 times the terminal miss change and a smooth success bonus, with the combined adjustment limited to 25 mm of cost. An unsafe path cannot be reinstated by this score. Execute only the first command and replan from the next camera estimate. The V68 branch fee is zero here.

## What the timer includes

The main P95 pools **every** call made by one policy across the 108 primary layouts. This includes the initial probe decision, geometric and policy checks, GPU screening and synchronization when used, solver verification, selection, rejected searches and early stops. The denominator changes when policies take different numbers of pushes. The benchmark also reports search-only and push-specific clocks. Camera processing, physical execution, model loading and initial warm-up are outside this planner timer. A percentile below 100 ms permits individual overruns. The two concurrent simulators share one RTX 4090.

## Does this batch size benefit from a GPU?

We [rebuilt](../cycle_lab/screen_check.py) all 86 screening batches from the two V71 acquisition rounds. The CPU and RTX 4090 ranked the 3,810 proposals in exactly the same order. Maximum score disagreement was 4.2 × 10⁻¹⁷. Both devices received eight warm-up batches. We alternated the order of the devices for six repeats per batch and included the transfer back to the host. These [measurements](../reference/cycle/screen_check.json) were taken on the capture host with simulation jobs still running.

| Screening only | Evaluations | Median | P95 |
|---|---:|---:|---:|
| CPU, one PyTorch thread | 516 | 0.386 ms | 0.512 ms |
| CUDA, RTX 4090 | 516 | 1.348 ms | 4.285 ms |

The largest batch had just 90 proposals. At this scale CPU screening was faster. A planner-level timing difference also reflects the search depth, number of finalists, early exits and solver work. It cannot be attributed to CUDA alone. Run `python -m cycle_lab.screen_check` to check the order again and retime both paths on a CUDA host.

## When a new checkpoint may take over

Retention during training and promotion to default are separate. Candidate one failed the paired-return guard. Candidate two was retained after [offline checks](../reference/cycle/learning/round2/training.json). Before testing, we compared this checkpoint with V46 on a separate set of 12 layouts. Promotion requires at least eight passes, a posterior probability of winning a discordant pair of at least 0.80 under a uniform prior, no extra neighbor breaches, all probes executed without early contact, at least three fifth searches and both fifth-search and all-call P95 strictly below 100 ms.

| Qualification | Joint passes | Breaches | Early contacts | All-call P95 | Fifth-search P95 |
|---|---:|---:|---:|---:|---:|
| V46 | 6/12 | 3 | 0 | 109.55 ms | 93.85 ms |
| V72 | 5/12 | 5 | 0 | 83.76 ms | 70.56 ms |

The challenger won one discordant pair and lost two. Its posterior probability was 0.3125. [Promotion](../reference/cycle/qualify/promotion.json) kept V46 as the default. The independent experiment still runs the challenger and V46 on every layout. The `--champion` option checks the qualification manifest and returns to V46 if it is missing or stale.

## Read the controls literally

Each ablation is a fresh physical execution. `nogen` removes transported proposals. `noworld` removes the V69–70 path correction and its direct charge, so learned scores also see different paths. `nolearn` zeroes the final return, reach and actor costs. It keeps the learned earlier search and the world correction. `noadapt` substitutes the seed network. The paired full arm retains the same candidate and latency budgets. On twelve layouts, full passed 10, the seed passed 8, and each of the other three controls passed 9. None of the paired comparisons establishes a reliable gain. Replaying a frozen candidate set isolates scoring changes but cannot estimate the outcome of an unexecuted action.
