# 07 · Audit paired Franka trials

**V41–V48 · Evaluation from measured trajectories**

[Previous](06-mpc.md) · [Course](README.md) · [Source](lessons/trials.py) · [Reuse](REUSE.md)

V48 searched faster than V46 on the same 104 layouts. Did more objects actually reach their goals without disturbing their neighbors?

## Rescore the original simulation outcomes

```sh
python lab.py 7
```

```text
Low 000 V48   target 6.43 mm   peak 20.20 mm at tick 2256   last 20.20 mm
V46   joint 46/104   endpoint-only 46/104   recorded search p95 114.36 ms
V48   joint 33/104   endpoint-only 33/104   recorded search p95 103.36 ms
Both 26   V46 only 20   V48 only 7   neither 51   exact p 0.0192
```

These figures come from recorded Isaac Sim trials. The script reads the [compact summary](lessons/data/trials.json) for all 208 executions and independently rescans the complete Low 000 V48 motion trace. Every row of `lessons/data/low-000.bin` is six little-endian float32 values in meters, ordered by target XY and two neighbor XY centers. Its 2,518 samples include reset. The checksum and recomputed summary must match.

For all 208 raw traces use the [1.6 MB starter](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip). Its motion stream is also the source for `build.py --refresh`. The recorded search times describe the original machine. This exercise does not run Isaac Sim or time your CPU.

## Score each layout once

The target must finish within 10 mm of its goal. For both neighbors compute the maximum distance from their **own** reset positions over all 240 Hz samples. The largest such distance must stay at or below 20 mm. A single brief excursion can fail a trial. Low 000 V48 reaches the target but exceeds the drift limit by about 0.20 mm.

The paired table has 26 shared successes, 51 shared failures and 27 disagreements. The change from V46 to V48 is $(7-20)/104=-12.5$ percentage points. Under the additional assumption of independent layout pairs with equally likely disagreement directions, a two-sided exact McNemar test conditions on those 27 disagreements. It gives

$$
p=2\sum_{k=0}^{7}\binom{27}{k}2^{-27}\approx0.0192.
$$

This exploratory calculation concerns the paired outcomes in this study. It neither isolates the effect of a particular training module nor establishes transfer to hardware. Both controllers saw 52 layouts per friction group. The experiment used a fixed controller execution order.

For latency, pool the 316 V46 and 307 V48 recorded post-probe search durations **separately**. Sort each list and interpolate at zero-based rank $0.95(n-1)$. Do not resample the individual planning calls as independent placement trials. The [V48 protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN_PROTOCOL.md) sets a search p95 below 120 ms and at least 58 joint successes. V48 met the timing goal only.

## Exercise · Test the definition of safety

```sh
python lab.py 7 --drift-mm 21
python lab.py 7 --drift-mm 17
```

At 21 mm V48 rises to 34/104. At 17 mm V46 passes 30 trials using the entire path and 31 using only the endpoint. Inspect `high-005` in the summary. Its final neighbor displacement is 16.51 mm and the peak is 17.64 mm. These are sensitivity checks on fixed recordings. Keep the 20 mm comparison as the published result.

## Project connection

[V41–V42](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REFINE.md) learn from failures. [V43–V44](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/STEER.md) study continuation values and feedback. [V45–V46](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/PASSAGE.md) explore early detours and terminal reachability. The [V47 alternatives](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN_LEARNING.md) and [V48 backward planner](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/return_lab/backward.py) lead to the [paired study](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN.md). V46 passed 47 layouts in its earlier study and 46 when rerun on this newer set. Only the latter count is a matched comparison here.

For a final challenge, revisit [rotation memory](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN_LONG.md). Ask why a predictor can improve angular increments yet lose to a policy that freezes its predicted orientation after one second.
