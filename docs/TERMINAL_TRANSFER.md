# V56 · Does a friction change alter the outcome on the same layout?

[Crossed protocol](../terminal_lab/transfer.py) · [32 new executions and scores](../reference/terminal/swap/summary.json) · [Main results](TERMINAL_RESULTS.md) · [Reproduction](TERMINAL_REPRODUCE.md)

**V56 passed nine of 16 layouts at lower friction and seven at higher friction.** Increasing the target coefficient gained two successes and lost four. The two shape families responded differently. There are only eight layouts per family.

The primary study varies shape and friction together. This supplementary check was added during the study, before the final eight pairs in either family had run. We took IDs 046–053 in each family, held the scheduled poses, target mass, neighbor properties and goal fixed and swapped only the target object's static and dynamic friction coefficients. This compares two assigned coefficients, 0.173 and 0.493. The controller estimates material response from its own probe. The scene names in the archive refer to the **original family**. For example, `swap/high/full-000` repeats High 046 with the lower coefficient.

Each row below compares the same layouts. The experiment reuses 32 original executions and adds 32. These 16 layouts count once each in the original 108 and contribute no extra primary successes. No crossed results were used for training or qualification.

| Policy | Family | Passes at 0.173 | Passes at 0.493 | Gained / lost as friction rises |
|---|---|---:|---:|---:|
| V46 | Low · target 9 | 4/8 | 5/8 | 2 / 1 |
| V46 | High · target 13 | 5/8 | 3/8 | 0 / 2 |
| V56 | Low · target 9 | 4/8 | 4/8 | 2 / 2 |
| V56 | High · target 13 | 5/8 | 3/8 | 0 / 2 |

| Policy | Mean target error at 0.173 | At 0.493 | Breaches at 0.173 | At 0.493 |
|---|---:|---:|---:|---:|
| V46 | 10.16 mm | 19.79 mm | 3 | 2 |
| V56 | 13.34 mm | 17.72 mm | 1 | 0 |

V56 gained Low 050 and 051. It lost Low 048 and 053 and High 047 and 051. On the lower-friction rerun of High 046, V56 lost the visual pose after four pushes. The final target error was 37.93 mm and peak neighbor drift was 16.98 mm. That failed episode stays in the denominator.

Replaying the supplementary captures recovered **150 decisions, 133 pushes and 237 visual corrections across 83,587 physics ticks**. The audit checks reset and goal equality, reads back the assigned properties and reconstructs control from the captured RGB-D frames and hand impulses. These are single simulated executions per condition. Sensor and execution variation remain possible. The results cover friction transfer on two tabletop arrangements and cannot establish generalization to arbitrary materials or environments.

```sh
python -m unittest discover -s tests -p "test_terminal_transfer.py"
python -m terminal_lab.transfer reference/terminal
```
