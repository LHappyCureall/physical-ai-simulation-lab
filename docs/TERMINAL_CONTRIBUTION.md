# V56 · Which scores changed the next Franka command?

[Decision records](../reference/terminal/contribution.json) · [Independent reconstruction](../terminal_lab/contribution.py) · [Online controller](../terminal_lab/planner.py) · [Onset classifier](TERMINAL_ONSET.md)

**The two learned adjustments changed 44 of 300 executed post-probe commands across 36 of 108 layouts.** The preferred queue changed 54 times. Ten of those changes preserved the immediate command. With pose correction retained, removing the onset cost changed 30 commands. With onset cost retained, removing pose correction changed 33. The counts overlap.

These are local comparisons at states visited by V56. All four rankings use the same logged candidates, feasibility decisions and original order for ties. The study determines which term changed the ranking at that decision. Only the chosen command has an observed outcome. Replanning after an alternative command could change every later observation, candidate and decision.

## Reconstructing the four choices

The audit covers both 54-layout groups of the paired experiment. It rechecked all 1,697 finalists, including rejected candidates. There were eight searches with no feasible queue. Of 300 executed decisions across 103 layouts, 294 had at least two feasible first commands. The first probe and stops without a command are excluded.

The base cost already includes V56 candidate generation and its terminal search. The V46 comparison comes from a separate executed trajectory. For each target push, the audit recomputes the V54 onset scores and V55 pose correction from the recorded observation, nominal first pose, candidate command, inferred material properties and preceding hand impulse. It inverts the translation and yaw applied to the remaining path to recover its nominal endpoint. No future measured state enters the reranking.

Let $d$ and $d'$ be the nominal and corrected terminal miss in mm. With $g(d)$ equal to $(12-d)/6$ clipped to [0, 1], the pose term in mm is

$$
C_P = w(d'-d)-7[g(d')-g(d)].
$$

The weight is 0.92 with at most two strokes remaining and 0.55 earlier. Let $m$ be the maximum first-stroke neighbor displacement forecast over five physical hypotheses in mm. The onset term is

$$
C_O = [1+6\,\mathrm{clip}((m-6)/12,0,1)]\,(p_{2+}+0.38p_1).
$$

Both terms are zero for deliberate neighbor moves. This asymmetry matters when a target push competes with a move. The onset scores come from class-balanced training. They are uncalibrated. Cost differences below use equivalent mm in the ranking objective. They do not measure changes in physical accuracy.

| Ranking change | Queue switches | Command switches | Layouts with command switch | Body switches | Median advantage over previous winner, mm |
|---|---:|---:|---:|---:|---:|
| Base → pose | 50 | 39 | 37 | 2 | 0.206 |
| Base → onset | 25 | 25 | 24 | 4 | 0.497 |
| Base → full | 54 | 44 | 36 | 6 | 0.416 |
| Pose → full | 30 | 30 | 27 | 4 | 0.312 |
| Onset → full | 43 | 33 | 31 | 2 | 0.314 |

The median compares the new and previous winners under the new cost, restricted to changed commands. Comparing each full winner with its closest feasible rival having a different first command gives a median margin of 0.383 mm over the 44 changes. Eleven margins were below 0.1 mm. All 44 changes moved a command endpoint by at least 1 mm or changed its duration by at least 1 ms.

Of the 44 switches, 14 required only the onset term, 23 only the pose term and five required both. In two decisions either term alone produced the full command. In another 16 decisions, a single adjustment would have changed the command but the combination returned to the base choice. The remaining 240 commands were identical across all rankings.

## Where changes occurred

The last two columns count first-command changes upon removing one term from the full score. They can include decisions where the full and base commands agree.

| Strokes remaining before execution | Decisions | At least two commands | Full vs base | Remove onset | Remove pose |
|---|---:|---:|---:|---:|---:|
| 4 | 103 | 100 | 5 | 3 | 2 |
| 3 | 90 | 89 | 10 | 5 | 9 |
| 2 | 62 | 60 | 14 | 11 | 9 |
| 1 | 45 | 45 | 15 | 11 | 13 |

The final two stages account for 29 of 44 changed commands. The low-friction group had 18 changes in 151 decisions, the high-friction group 26 in 149. Comparing stages is descriptive because easy layouts can finish early.

| Observed paired outcome | Layouts | Decisions on V56 path | Full vs base | Remove onset | Remove pose |
|---|---:|---:|---:|---:|---:|
| Both pass | 52 | 134 | 16 | 11 | 14 |
| V56 alone passes | 6 | 20 | 2 | 1 | 2 |
| V46 alone passes | 11 | 41 | 7 | 4 | 6 |
| Both fail | 39 | 105 | 19 | 14 | 11 |

The paired pass criterion requires final target miss at most 10 mm and peak neighbor displacement at most 20 mm throughout the recording. V56 passed 58 layouts and V46 passed 63. Only two of six V56-only successes and six of eleven V46-only successes had a full-versus-base command change. The aggregate difference cannot be assigned to either score by replaying a fixed candidate pool.

## Two decisions in context

These are the lowest numbered cases with a changed immediate command and a discordant outcome in each direction. Candidate indices are zero-based within that V56 decision. Stroke numbers below include the probe as stroke one.

### Low 013 · Pose correction changed the final approach

[Full recording log](../reference/terminal/paired/low/full-013.json) · [V46 log](../reference/terminal/paired/low/v46-013.json)

After four strokes the target was 29.55 mm from the goal. All five final candidates were feasible. Candidate 3 led candidate 4 by just 0.038 mm under the base score. Applying the pose correction gave candidate 4 a 0.260 mm lead over 3. Adding onset cost kept 4 ahead, with 2 now the closest rival, 0.172 mm behind.

| Final push candidate | Base | Pose only | Onset only | Full |
|---|---:|---:|---:|---:|
| 2 | −38.025 | −36.535 | **−37.321** | −35.831 |
| 3 | **−38.426** | −37.095 | −37.025 | −35.694 |
| 4 | −38.388 | **−37.354** | −37.037 | **−36.004** |

Candidate 4 shifted the start point by 7 mm relative to 3 while preserving the endpoint and duration. The executed push reduced the miss to **1.19 mm**. Peak neighbor displacement was 8.69 mm. V46 finished at 25.39 mm, having already followed a different path before stroke five. The pose adjustment explains the switch to 4. The recording cannot establish what candidate 3 would have achieved.

### High 012 · Onset cost redirected a push to the neighbor

[Full recording log](../reference/terminal/paired/high/full-012.json) · [V46 log](../reference/terminal/paired/high/v46-012.json)

On stroke two the preferred queue changed from 7 to 5 while preserving the first command. On stroke four the base and pose-only rankings both selected candidate 0, a target push. After pose adjustment it led candidate 4, a neighbor move, by 0.107 mm. Its worst first-step displacement forecast was 18.30 mm. The onset cost added 4.639 mm to candidate 0 and zero to candidate 4, reversing the order by 4.532 mm.

| Fourth push candidate | Base | Pose only | Onset only | Full |
|---|---:|---:|---:|---:|
| 0 · Target | **−21.006** | **−19.607** | −16.367 | −14.968 |
| 4 · Neighbor | −19.499 | −19.499 | **−19.499** | **−19.499** |

The target miss moved from 29.11 to 29.27 mm during the neighbor action. On stroke five pose correction switched the command from 1 to 0, moving a command endpoint by 5 mm. The full margin was 0.384 mm. The final miss was **11.07 mm**, 1.07 mm beyond tolerance, with 16.13 mm peak neighbor displacement. V46 had reached 6.48 mm in four strokes. The example motivates testing an explicit opportunity cost for using a scarce remaining stroke on a neighbor. The alternative target push from this V56 state remains unobserved.

## When a score changes the contact body

Four of the 30 changes attributable to adding the onset cost on top of the pose correction switched from a target push to a neighbor push. In each of these four episodes V56 kept both neighbors inside the 20 mm limit and missed the target. These are outcome-selected diagnostics. Three of the four also failed under V46, so the observed failures do not establish that the alternate push would have worked.

| Layout | Push | V56 final error | Peak neighbor drift | V46 outcome |
|---|---:|---:|---:|---|
| Low 035 | 4 | 19.83 mm | 14.37 mm | Fail |
| Low 049 | 4 | 14.89 mm | 17.36 mm | Fail |
| High 012 | 4 | 11.07 mm | 16.13 mm | Pass |
| High 032 | 3 | 23.18 mm | 18.36 mm | Fail |

To retrieve the four records, filter `cases[].decisions[]` in the [audit JSON](../reference/terminal/contribution.json) for `contrasts.onset_given_pose.body`. The logged `stroke` index starts at zero. Check the two finalists selected by `winners.pose` and `winners.full` in each raw plan. Testing the alternative requires new branch executions. A useful next control would charge an explicit cost for consuming a late stroke on a neighbor unless the predicted next reach improves.

## Reproduce

From the repository root, the checks below use NumPy, the historical models and paired recordings. They require no simulation or new training. The archive stores the four winning indices, score vectors in base, pose, onset and full order, action differences and margins for each decision.

```powershell
python -m unittest discover -s tests -p 'test_terminal_contribution*.py'
python -m terminal_lab.contribution reference/terminal
```
