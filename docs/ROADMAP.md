# From autonomous exploration to self-learning

[Home](../README.md) · [Experiment index](EXPERIMENTS.md) · [Active experiment](SELF_LEARNING.md) · [Collection control](ACQUISITION.md)

Our goal is a robot that can identify gaps in its model, plan a useful interaction, learn from the observation and decide whether the update deserves to influence its next task. The work so far uses simulated Franka pushes with configured objects, surfaces and goals. A human still specifies the task, training protocol and acceptance tests.

| Stage | Question | Evidence and status |
|---|---|---|
| 1 · Perception and identification | What is present, and how does it respond? | [Probe pushes](../PROBE_TO_PUSH.md) and [RGB-D lessons](../tutorials/02-rgbd.md) cover shape, mass and friction. |
| 2 · Prediction and planning | Can the robot predict contact and use the prediction? | [Spatial contact](SPATIAL.md), [implicit gradients](ADJOINT.md) and [paired Franka control](RETURN.md) expose rotation drift, model bias and failures to complete a placement. |
| 3 · Autonomous exploration | Which action is informative within the predicted motion limit? | [V50](CONTINUAL_EXPLORE.md) chose five different commands and collected 37 new target labels on 16 layouts. Three layouts still breached the displacement limit. |
| 4 · Continual self-learning | When should a revised model take control, and when should it revert? | **First closed-loop study completed.** [V51](CONTINUAL_LEARNING.md) accepted one of four updates. [V52](CONTINUAL_RESULTS.md) used the frozen predictor to choose actions on 108 new layouts. The improvement in overall success remains unproven. |

## Next experiments

1. **Make the last push achievable.** After four pushes V52 passed 42 layouts versus 36 for V46. Among 46 still pending without a breach, V52 could propose a feasible predicted hit on only eight. Use training-only branches to compare new contact points, alternative third and fourth pushes and terminal reachability. Separate a missing candidate from a bad ranking decision.
2. **Recognize contact transitions.** The action classifier missed all 38 single-onset labels on the main test. Examine impulse chatter, class-balanced training and calibration. Compare the [separate onset classifier](CONTINUAL_LONG.md) with the current action model on new data before connecting it to planning. Track repeated-impact orientation error and the simple frozen-pose control.
3. **Test learning across sessions.** Repeat active and ordinary collection with multiple training seeds. Keep untrained retention and validation sets, record every rejected update, and check prior tasks after each accepted change. Extend the gate to compare closed-loop behavior before automatic promotion.
4. **Keep a fresh control test.** V52 layouts have been inspected. Reserve new layouts for future controllers. Retain the goal of at least 55% joint success, planning p95 below 120 ms and an improvement over V46 without more neighbor breaches. Report sensing and execution separately.

## 当前判断

第四阶段已完成首次分批更新、旧任务复测、自动回滚和冻结后闭环执行。V52 达到了规划耗时目标，联合成功率仍为 42.6%。下一步优先解决第四推后缺少可行末端动作，以及单次接触漏判。保留 V46 作为对照，直到新策略能在独立配对实验中稳定提升成功率。
