# From autonomous exploration to self-learning

[Home](../README.md) · [Experiment index](EXPERIMENTS.md) · [Active experiment](SELF_LEARNING.md) · [Collection control](ACQUISITION.md)

Our goal is a robot that can identify gaps in its model, plan a useful interaction, learn from the observation and decide whether the update deserves to influence its next task. The work so far uses simulated Franka pushes with configured objects, surfaces and goals. A human still specifies the task, training protocol and acceptance tests.

| Stage | Question | Evidence and status |
|---|---|---|
| 1 · Perception and identification | What is present, and how does it respond? | [Probe pushes](../PROBE_TO_PUSH.md) and [RGB-D lessons](../tutorials/02-rgbd.md) cover shape, mass and friction. |
| 2 · Prediction and planning | Can the robot predict contact and use the prediction? | [Spatial contact](SPATIAL.md), [implicit gradients](ADJOINT.md) and [paired Franka control](RETURN.md) expose rotation drift, model bias and failures to complete a placement. |
| 3 · Autonomous exploration | Which action is informative within the predicted motion limit? | **Current.** V49 chose a different command in 15 of 32 opportunities and learned 40 corrections from camera observations. The [ordinary-action control](ACQUISITION.md) shows why the cost of exploration matters. |
| 4 · Continual self-learning | When should a revised model take control, and when should it revert? | **First component tested.** V49 updates a small prediction model during collection, then freezes it. It has no validated mechanism to promote an update into closed-loop execution. |

## Next experiments

These are proposed acceptance tests. The V49 test set has already been inspected. Use fresh holdouts for future decisions.

1. **Separate contact from free motion.** Log missed touches, object-to-object impacts and free motion separately. Compare a contact-conditioned rotation correction with the current yaw residual and a zero correction. Give every candidate the same command, RGB-D history and impulse information available at decision time. Keep simulator truth for scoring.
2. **Repeat the data collection.** Use several independent learning seeds per surface and unseen layouts. Compare ordinary and informative choices under equal push budgets. Report both the number of useful labels and the cost in failed placements, neighbor breaches and recovery moves. Keep a fixed archive from earlier conditions to detect forgetting.
3. **Test an update before using it.** Fit on exploration data only. Choose between the current and proposed checkpoint on a distinct validation set. Freeze the choice before the final test. Require credible improvements in prediction without a regression on rotation or earlier conditions. Keep the previous weights and the original V46 controller available for rollback. A failed check leaves the deployed simulation policy unchanged.
4. **Run a separate control trial.** Execute both policies on at least 104 fresh paired layouts. Compare actual goal hits, joint passes, full-path displacement, pose losses and planner search p95. Retain the existing goals of 55% joint success and search p95 below 120 ms. Require an improvement against the paired baseline without more neighbor breaches. Report sensing and execution time separately. A same-action forecast test cannot satisfy this step.

## 当前判断

第三阶段已能在给定任务内自主选择试推，并用 RGB-D 观测自动生成学习信号。第四阶段只验证了在线更新和冻结评测。新模型还没有在独立的闭环任务中证明自己，因此继续使用 V46 执行。下一步先区分未接触、单次接触和连续碰撞造成的姿态误差，再用不同学习种子、旧任务回归测试和全新布局决定是否允许更新进入控制。
