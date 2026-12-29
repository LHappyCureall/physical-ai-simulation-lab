# Experiment index · 实验索引

[Home](../README.md) · [中文主页](README.zh-CN.md) · [V43 weights](../reference/steer/learning/weights.npz) · [V44 pilot records](../reference/steer/pilot/)

A version can introduce a model, a controller or an evaluation. Two versions often share a report and a directory. Each score link below points to a primary result. Open the archive for additional controls, model files, videos and manifests. The first experiment stores its files at the root of `reference`.

版本号表示实验阶段。相邻版本经常共用实验报告和数据目录。点击版本号读报告，点击 Scores 看结果，点击目录名查看该阶段保存的数据、权重和演示。部分阶段使用解析模型或复用旧权重，没有独立训练文件。

| Version · 报告 | Experiment | Scores · 结果 | Archive · 目录 |
|---|---|---|---|
| [V128](DESCENT_RESULTS.md) | [Franka risk control and withdrawal](DESCENT_CONTROL.md) · [Films](DESCENT_VIDEO.md) | [108 pairs](../reference/descent/scores/paired.json) · [72 ablations](../reference/descent/scores/ablate.json) · [Portable review](../examples/v128-review.zip) | [descent](../reference/descent/) |
| [V127](DESCENT_WORLD.md) | Signed rotation hypotheses and tilt risk calibration | [Matched forecasts](../reference/descent/rollout.json) · [Calibration](../reference/descent/uncertainty.json) | [world](../reference/descent/world/) |
| [V126](DESCENT_LEARNING.md) | Pre-contact RGB-D checks and learning from executed branches | [24 pairs](../reference/descent/checkpoints/audit.json) · [Training](../reference/descent/learning/training.json) · [Withdrawal test](DESCENT_CONTROL.md#withdrawal-test) | [learning](../reference/descent/learning/) |
| [V125](DESCENT_CONTROL.md) | Swept paddle volume along a learned descent path | [Path fit](../reference/descent/tracking/fit.json) · [Incident](../reference/descent/incident.json) | [tracking](../reference/descent/tracking/) |
| [V124](GUARD_RESULTS.md) | [Franka with early contact constraints](GUARD_CONTROL.md) · [Films](GUARD_VIDEO.md) | [108 pairs](../reference/guard/scores/paired.json) · [60 ablations](../reference/guard/scores/ablate.json) · [Portable review](../examples/v124-review.zip) | [guard](../reference/guard/) |
| [V123](GUARD_WORLD.md) | Recurrent angular residuals and extreme-event replay | [Forecasts](../reference/guard/rollout.json) · [Calibration](../reference/guard/uncertainty.json) | [world](../reference/guard/world/) |
| [V122](GUARD_LEARNING.md) | Learning from alternate early contacts | [40 matched interventions](../reference/guard/checkpoints/audit.json) · [Training](../reference/guard/learning/training.json) | [learning](../reference/guard/learning/) |
| [V121](GUARD_CONTROL.md) | Predicting drift and braking during a push | [Risk and return](../reference/guard/early.json) · [Feedback](../reference/guard/release.json) | [checkpoints](../reference/guard/checkpoints/) |
| [V120](FINALE_RESULTS.md) | [Joint MPC and three-dimensional tilt](FINALE_CONTROL.md) · [Films](FINALE_VIDEO.md) | [108 pairs](../reference/finale/scores/paired.json) · [60 ablations](../reference/finale/scores/ablate.json) · [Offline review](../examples/v120-review.zip) | [finale](../reference/finale/) |
| [V119](FINALE_WORLD.md) | Angular momentum transfer and extreme rotation | [Rollout](../reference/finale/rollout.json) · [Tilt](../reference/finale/tip.json) · [Errors](../reference/finale/uncertainty.json) | [world](../reference/finale/world/) |
| [V118](FINALE_VALUE.md) | Matched actions and offline policy gradients | [Full trials](../reference/finale/branches/audit.json) · [Restored states](../reference/finale/checkpoints/audit.json) | [learning](../reference/finale/learning/) |
| [V117](FINALE_VALUE.md) | Reachability with two or fewer pushes | [Terminal forecasts](../reference/finale/value.json) | [model](../finale_lab/value.py) |
| [V116](RESERVE_RESULTS.md) | [Franka push and lift](RESERVE_CONTROL.md) · [Films](RESERVE_VIDEO.md) | [108 pairs](../reference/reserve/scores/paired.json) · [60 ablations](../reference/reserve/scores/ablate.json) · [Review ZIP](../examples/v116-review.zip) | [reserve](../reference/reserve/) |
| [V115](RESERVE_WORLD.md) | Extreme rotation replay and three momentum hypotheses | [Rollout](../reference/reserve/rollout.json) · [Uncertainty](../reference/reserve/uncertainty.json) | [world](../reference/reserve/world/) |
| [V114](RESERVE_CONTROL.md#v114--push-release-and-settle) | Risk through lift and adaptive RGB-D feedback | [Calibration](../reference/reserve/lift.json) · [Release traces](../reference/reserve/release.json) | [controller](../reserve_lab/servo.py) |
| [V113](RESERVE_REACH.md) | Remaining-budget learning and early recovery | [Training](../reference/reserve/learning/training.json) · [Independent forecasts](../reference/reserve/reach.json) | [learning](../reference/reserve/learning/) |
| [V112](RESCUE_RESULTS.md) | [Adaptive Franka MPC](RESCUE_CONTROL.md) and [films](RESCUE_VIDEO.md) | [108 pairs](../reference/rescue/scores/paired.json) · [60 ablations](../reference/rescue/scores/ablate.json) · [Review ZIP](../examples/v112-review.zip) | [rescue](../reference/rescue/) |
| [V111](RESCUE_WORLD.md) | Angular momentum estimates and extreme rotation risk | [Open loop](../reference/rescue/rollout.json) · [Profiles](../reference/rescue/uncertainty.json) | [world](../reference/rescue/world/) |
| [V110](RESCUE_LEARNING.md) | Counterfactual support estimates and continued training | [Training](../reference/rescue/learning/training.json) · [Policy](../reference/rescue/policy.json) | [learning](../reference/rescue/learning/) |
| [V109](RESCUE_CONTROL.md#physical-restarts) | Short recovery after an empty search | [Eight prior stops](../reference/rescue/restarts/results.json) · [Independent trials](../reference/rescue/recovery.json) | [restarts](../reference/rescue/restarts/) |
| [V108](ANCHOR_RESULTS.md) | [Risk-aware Franka MPC](ANCHOR_CONTROL.md) and [films](ANCHOR_VIDEO.md) | [108 pairs](../reference/anchor/scores/paired.json) · [60 ablations](../reference/anchor/scores/ablate.json) · [Review ZIP](../examples/v108-review.zip) | [anchor](../reference/anchor/) |
| [V107](ANCHOR_LEARNING.md) | Conservative action values and preference distillation | [Training](../reference/anchor/learning/training.json) · [Policy audit](../reference/anchor/policy.json) | [learning](../reference/anchor/learning/) |
| [V106](ANCHOR_WORLD.md) | Contact timing, angular transfer and visual refresh | [Forecasts](../reference/anchor/rollout.json) · [Timing](../reference/anchor/uncertainty.json) | [world](../reference/anchor/world/) |
| [V105](ANCHOR_CONTROL.md#fallback-decision) | Predicting contact feasibility and restoring conventional strokes | [24 learning pairs](../reference/anchor/explore/results.json) · [12 fallback comparisons](../reference/anchor/forks/effects.json) | [forks](../reference/anchor/forks/) |
| [V104](VECTOR_RESULTS.md) | [Closed-loop Franka MPC](VECTOR_CONTROL.md) and [films](VECTOR_VIDEO.md) | [108 pairs](../reference/vector/scores/paired.json) · [60 ablations](../reference/vector/scores/ablate.json) · [Review ZIP](../examples/v104-review.zip) | [vector](../reference/vector/) |
| [V103](VECTOR_LEARNING.md) | Paired return gradients, replay and [adaptive GPU screening](VECTOR_CONTROL.md#what-the-gpu-predicts) | [Training](../reference/vector/learning/training.json) · [Generated actions](../reference/vector/policy.json) | [learning](../reference/vector/learning/) |
| [V102](VECTOR_WORLD.md) | Positive and negative angular momentum hypotheses | [Open loop](../reference/vector/rollout.json) · [Uncertainty](../reference/vector/uncertainty.json) | [world](../reference/vector/world/) |
| [V101](VECTOR_CONTROL.md#physical-restarts) | Active contact exploration after a probe | [24 training pairs](../reference/vector/explore/results.json) · [12 independent follow-ups](../reference/vector/forks/results.json) | [explore](../reference/vector/explore/) |
| [V100](TANDEM_RESULTS.md) | [Continual learning](TANDEM_LEARNING.md) and [policy selection](TANDEM_CONTROL.md#automatic-promotion) · [Films](TANDEM_VIDEO.md) | [108 pairs](../reference/tandem/scores/paired.json) · [60 ablations](../reference/tandem/scores/ablate.json) · [Review ZIP](../examples/v100-review.zip) | [tandem](../reference/tandem/) |
| [V99](TANDEM_CONTROL.md#joint-position-and-drift-cost) | Joint goal and drift costs | [Held-out restarts](../reference/tandem/forks/results.json) | [forks](../reference/tandem/forks/) |
| [V98](TANDEM_WORLD.md) | Angular impulse transfer and risk calibration | [Uncertainty](../reference/tandem/uncertainty.json) · [Forecasts](../reference/tandem/rollout.json) | [world](../reference/tandem/world/) |
| [V97](TANDEM_CONTROL.md#physical-restarts) | Explore the second push from a restored probe | [32 pairs](../reference/tandem/explore/results.json) · [Controllability](../reference/tandem/policy.json) | [explore](../reference/tandem/explore/) |
| [V96](LATERAL_RESULTS.md) | [Branch returns](LATERAL_LEARNING.md) and [policy selection](LATERAL_CONTROL.md#automatic-promotion) · [Films](LATERAL_VIDEO.md) | [108 pairs](../reference/lateral/scores/paired.json) · [60 ablations](../reference/lateral/scores/ablate.json) · [Review ZIP](../examples/v96-review.zip) | [lateral](../reference/lateral/) |
| [V95](LATERAL_WORLD.md) | Extreme rotation errors and uncertainty by horizon | [Coverage and tail risk](../reference/lateral/uncertainty.json) | [world](../reference/lateral/world/) |
| [V94](LATERAL_CONTROL.md#from-observation-to-action) | Directional contacts and physical restarts | [Restored states](../reference/lateral/forks/results.json) | [forks](../reference/lateral/forks/) |
| [V93](LATERAL_LEARNING.md) | Predict lateral error after push two | [Checkpoint comparison](../reference/lateral/policy.json) | [learning](../reference/lateral/learning/) |
| [V92](RELAY_RESULTS.md) | [Continual learning](RELAY_LEARNING.md) and [policy selection](RELAY_CONTROL.md#automatic-promotion) · [Films](RELAY_VIDEO.md) | [108 pairs](../reference/relay/scores/paired.json) · [72 ablations](../reference/relay/scores/ablate.json) · [Review ZIP](../examples/v92-review.zip) | [relay](../reference/relay/) |
| [V91](RELAY_CONTROL.md) | Fourth-to-fifth push handoff and secondary contact search | [Execution returns](../reference/relay/learning/training.json) · [Physical restarts](../reference/relay/forks/results.json) | [learning](../reference/relay/learning/) |
| [V90](RELAY_WORLD.md) | Recurrent spin reversal and angular impulse prediction | [Momentum](../reference/relay/momentum.json) · [Forecasts](../reference/relay/rollout.json) | [world](../reference/relay/world/) |
| [V89](RELAY_CONTROL.md#v89--contact-and-consequences) | Predicting peak drift conditional on contact | [Historical evaluation](../reference/relay/risk/fit.json) · [Decision review](../reference/relay/scores/summary.json) | [risk](../reference/relay/risk/) |
| [V88](RECOVERY_RESULTS.md) | [Closed-loop recovery](RECOVERY_CONTROL.md), [six films](RECOVERY_VIDEO.md) and [reproduction](RECOVERY_REPRODUCE.md) | [108 pairs](../reference/recovery/scores/summary.json) · [Promotion](../reference/recovery/promotion.json) · [Review ZIP](../examples/v88-review.zip) | [recovery](../reference/recovery/) |
| [V87](RECOVERY_LEARNING.md) | Alternative actions at early stops and updates from measured returns | [Branches](../reference/recovery/branches/returns.json) · [Policy audit](../reference/recovery/policy.json) | [learning](../reference/recovery/learning/) |
| [V86](RECOVERY_WORLD.md) | Spin reversal and angular momentum balance | [Momentum](../reference/recovery/momentum.json) · [Rollouts](../reference/recovery/rollout.json) | [world](../reference/recovery/world/) |
| [V85](RECOVERY_CONTROL.md) | Second-push drift risk and active contact proposals | [Risk fit](../reference/recovery/risk/fit.json) · [Restarts](../reference/recovery/retry/results.json) | [risk](../reference/recovery/risk/) |
| [V84](BOUND_RESULTS.md) | [Risk-aware MPC](BOUND_CONTROL.md), [six films](BOUND_VIDEO.md) and [reproduction](BOUND_REPRODUCE.md) | [108 pairs](../reference/bound/scores/summary.json) · [First crossings](../reference/bound/crossing.json) · [Review ZIP](../examples/v84-review.zip) | [bound](../reference/bound/) |
| [V83](BOUND_LEARNING.md) | Failure replays, return learning and policy retention | [Branches](../reference/bound/branches/returns.json) · [Policy audit](../reference/bound/policy.json) | [learning](../reference/bound/learning/) |
| [V82](BOUND_WORLD.md) | Contact memory and angular momentum transfer | [Momentum](../reference/bound/momentum.json) · [Rollouts](../reference/bound/rollout.json) | [world](../reference/bound/world/) |
| [V81](BOUND_CONTROL.md) | Constrained travel and differentiable contact screening | [Risk fit](../reference/bound/travel/bound.json) · [48 physical interventions](../reference/bound/sweep/results.json) | [travel](../reference/bound/travel/) |
| [V80](DRIVE_RESULTS.md) | [Risk-aware MPC](DRIVE_CONTROL.md), [six films](DRIVE_VIDEO.md) and [reproduction](DRIVE_REPRODUCE.md) | [108 matched pairs](../reference/drive/scores/summary.json) · [Controls](../reference/drive/scores/ablate.json) · [Review ZIP](../examples/v80-review.zip) | [drive](../reference/drive/) |
| [V79](DRIVE_LEARNING.md) | Physical restarts, long returns and qualification | [Branches](../reference/drive/branches/returns.json) · [Updates](../reference/drive/learning/acquisition.json) | [learning](../reference/drive/learning/) |
| [V78](DRIVE_WORLD.md) | Angular transfer and decay in contact sequences | [Fit](../reference/drive/world/fit.json) · [Open-loop test](../reference/drive/rollout.json) | [world](../reference/drive/world/) |
| [V77](DRIVE_CONTROL.md) | Effective travel and backward reachability | [Distance error](../reference/drive/travel_eval.json) | [travel](../reference/drive/travel/) |
| [V76](STAGE_RESULTS.md) | [Adaptive MPC](STAGE_CONTROL.md), [six films](STAGE_VIDEO.md) and [reproduction](STAGE_REPRODUCE.md) | [108 matched pairs](../reference/stage/scores/summary.json) · [Controls](../reference/stage/scores/ablate.json) · [Review ZIP](../examples/v76-review.zip) | [stage](../reference/stage/) |
| [V75](STAGE_LEARNING.md) | Two policy updates with executed returns and retention tests | [Acquisition](../reference/stage/learning/acquisition.json) · [Qualification](../reference/stage/qualify/promotion.json) · [Policy](../reference/stage/policy.json) | [learning](../reference/stage/learning/) |
| [V74](STAGE_WORLD.md) | Differentiable spatial contact and angular momentum residuals | [Joint training](../reference/stage/world/fit.json) · [Four-step forecasts](../reference/stage/rollout.json) · [Angular momentum](../reference/stage/momentum.json) | [world](../reference/stage/world/) |
| [V73](STAGE_CONTROL.md) | Backward contact search and staged obstacle moves | [35-slot geometry checks](../reference/stage/access.json) · [Interactive grids](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage) | [paired](../reference/stage/paired/) |
| [V72](CYCLE_RESULTS.md) | [Hierarchical MPC](CYCLE_CONTROL.md), GPU screening, [six films](CYCLE_VIDEO.md) and [reproduction](CYCLE_REPRODUCE.md) | [108 matched pairs](../reference/cycle/scores/summary.json) · [Controls](../reference/cycle/scores/ablate.json) · [Review ZIP](../examples/v72-review.zip) | [cycle](../reference/cycle/) |
| [V71](CYCLE_LEARNING.md) | [Physical interventions](CYCLE_BRANCH.md), transported strokes, return updates and rollback | [Branches](../reference/cycle/branches/returns.json) · [Qualification](../reference/cycle/qualify/promotion.json) · [Policy](../reference/cycle/policy.json) | [learning](../reference/cycle/learning/) |
| [V70](CYCLE_WORLD.md) | Differentiable frictional contact and neural residual | [End-to-end fits](../reference/cycle/world/fit.json) · [Scanned shape comparison](../reference/cycle/footprint_eval.json) | [world](../reference/cycle/world/) |
| [V69](CYCLE_WORLD.md) | Recurrent world model on one to four executed pushes | [Training windows](../reference/cycle/world/windows.json) · [Independent rotation and position errors](../reference/cycle/rollout.json) | [world](../reference/cycle/world/) |
| [V68](FORK_RESULTS.md) | [Fourth-push planning](FORK_CONTROL.md), time-limited terminal search, [films](FORK_VIDEO.md) and [reproduction](FORK_REPRODUCE.md) | [Scores](../reference/fork/scores/summary.json) · [Ablations](../reference/fork/scores/ablate.json) · [Same histories](../reference/fork/alternatives.json) | [fork](../reference/fork/) |
| [V67](FORK_LEARNING.md) | Execution returns, replay, distillation and paired promotion | [Acquisition](../reference/fork/learning/acquisition.json) · [Gate](../reference/fork/qualify/promotion.json) · [Policy](../reference/fork/policy.json) | [learning](../reference/fork/learning/) |
| [V66](FORK_ROTATION.md) | Target yaw residual and multi-contact open-loop forecast | [Fit](../reference/fork/rotation/fit.json) · [Rollout](../reference/fork/rollout.json) | [rotation](../reference/fork/rotation/) |
| [V65](FORK_BRANCH.md) | Restored fourth-push alternatives with Franka | [Executed branches](../reference/fork/branches/scores.json) · [Returns](../reference/fork/branches/returns.json) | [branches](../reference/fork/branches/) |
| [V64](CLEARANCE_RESULTS.md) | Franka MPC on four unseen shapes, [rollback diagnostic](CLEARANCE_SHADOW.md), [films](CLEARANCE_VIDEO.md) and [reproduction](CLEARANCE_REPRODUCE.md) | [Scores](../reference/clearance/scores/summary.json) · [Ablations](../reference/clearance/scores/ablate.json) | [clearance](../reference/clearance/) |
| [V63](CLEARANCE_LEARNING.md) | [Restored failures](CLEARANCE_BRANCH.md), long-term returns, continued learning and promotion | [Branches](../reference/clearance/branches/scores.json) · [Gate](../reference/clearance/qualify/promotion.json) | [learning](../reference/clearance/learning/) |
| [V62](CLEARANCE_CONTROL.md) | Terminal success prediction and adaptive contact generation | [Fixed inputs](../reference/clearance/opportunity.json) · [Ranking](../reference/clearance/ranking.json) | [paired](../reference/clearance/paired/) |
| [V61](CLEARANCE_PROBE.md) | RGB-D approach clearance and a [paired contact stress test](CLEARANCE_STRESS.md) | [Probes](../reference/clearance/probe.json) · [Stress](../reference/clearance/stress/scores.json) | [stress](../reference/clearance/stress/) |
| [V60](BUDGET_RESULTS.md) | Four unseen shapes, [fourth and fifth pushes](BUDGET_CONTROL.md), [probe audit](BUDGET_PROBE.md) and [films](BUDGET_VIDEO.md) | [Scores](../reference/budget/scores/summary.json) · [Ablations](../reference/budget/scores/ablate.json) | [budget](../reference/budget/) |
| [V59](BUDGET_LEARNING.md) | Two exploration rounds with execution rewards and a separate promotion test | [Acquisition](../reference/budget/learning/acquisition.json) · [Gate](../reference/budget/qualify/promotion.json) | [learning](../reference/budget/learning/) |
| [V58](BUDGET_LEARNING.md) | Remaining-action value and policy learning | [Historical fit](../reference/budget/learning/seed/training.json) · [Checks](../reference/budget/learning/checks.json) | [seed](../reference/budget/learning/seed/) |
| [V57](BUDGET_BRANCH.md) | Matched restarts of failed physical trajectories | [Scores](../reference/budget/branches/scores.json) | [branches](../reference/budget/branches/) |
| [V56](TERMINAL_RESULTS.md) | Paired control, [friction exchange](TERMINAL_TRANSFER.md) and [films](TERMINAL_VIDEO.md) | [Scores](../reference/terminal/scores/summary.json) · [Ablations](../reference/terminal/scores/ablate.json) | [terminal](../reference/terminal/) |
| [V55](TERMINAL_EXPLORE.md) | Two exploration rounds, replay and [automatic promotion](TERMINAL_LEARNING.md) | [Adaptation](../reference/terminal/learning/training.json) · [Qualification](../reference/terminal/qualify/promotion.json) | [learning](../reference/terminal/learning/) |
| [V54](TERMINAL_ONSET.md) | Balanced contact-onset classification and [decision analysis](TERMINAL_CONTRIBUTION.md) | [Evaluation](../reference/terminal/onset/assessment.json) | [onset](../reference/terminal/onset/) |
| [V53](TERMINAL_LEARNING.md) | Inverse goal reachability and joint fourth/fifth push search | [Paired trials](../reference/terminal/scores/paired.json) | [terminal tree](../terminal_lab/backward.py) |
| [V52](CONTINUAL_RESULTS.md) | Learned Franka MPC on 108 new pairs · [video](CONTINUAL_VIDEO.md) | [Scores](../reference/continual/scores/summary.json) · [Ablations](../reference/continual/scores/ablate.json) | [continual](../reference/continual/) |
| [V51](CONTINUAL_LEARNING.md) | Continual updates, experience replay and automatic rollback | [Training log](../reference/continual/learning/training.json) | [learning](../reference/continual/learning/) |
| [V50](CONTINUAL_LONG.md) | Contact events, long rotation forecasts and [active exploration](CONTINUAL_EXPLORE.md) | [Dynamics](../reference/continual/long/scores.json) · [Exploration](../reference/continual/explore/scores.json) | [long](../reference/continual/long/) · [explore](../reference/continual/explore/) |
| [V49](SELF_LEARNING.md) | Autonomous exploration and [matched acquisition](ACQUISITION.md) | [Active](../reference/discovery/scores.json) · [Control](../reference/discovery/passive/comparison.json) | [discovery](../reference/discovery/) |
| [V48](RETURN.md) | Backward reachability and friction adaptation | [Scores](../reference/return/scores/summary.json) | [return](../reference/return/) |
| [V47](RETURN_LEARNING.md) | Counterfactual alternatives | [Scores](../reference/return/learning/scores.json) | [return](../reference/return/) |
| [V45–46](PASSAGE.md) | Failure ranking and shared contact solves | [Scores](../reference/passage/scores/summary.json) | [passage](../reference/passage/) |
| [V44](STEER.md) | Adaptive visual feedback | [Scores](../reference/steer/scores/pilot.json) | [steer](../reference/steer/) |
| [V43](STEER_LEARNING.md) | Learned continuation values | [Scores](../reference/steer/learning/scores.json) | [steer](../reference/steer/) |
| [V41–42](REFINE.md) | Failure replay and visual servoing | [Scores](../reference/refine/scores/summary.json) | [refine](../reference/refine/) |
| [V39–40](HORIZON.md) | Experience replay and long plans | [Scores](../reference/horizon/scores/summary.json) | [horizon](../reference/horizon/) |
| [V37–38](SEQUENCE.md) | Obstacle moves and route search | [Scores](../reference/sequence/scores/summary.json) | [sequence](../reference/sequence/) |
| [V35–36](REACH.md) | Contact reachability and values | [Scores](../reference/reach/scores/summary.json) | [reach](../reference/reach/) |
| [V33–34](FIDELITY.md) | Multi-fidelity control | [Scores](../reference/fidelity/scores/robot.json) | [fidelity](../reference/fidelity/) |
| [V31–32](SHOOTING.md) | Multiple shooting and warm starts | [Scores](../reference/shooting/scores/arm32test.json) | [shooting](../reference/shooting/) |
| [V29–30](ADJOINT.md) | Adjoint trajectory optimization | [Scores](../reference/adjoint/scores/arm30test.json) | [adjoint](../reference/adjoint/) |
| [V27–28](COUPLED.md) | Preconditioning and online control | [Scores](../reference/coupled/scores/arm28test.json) | [coupled](../reference/coupled/) |
| [V25–26](IMPLICIT.md) | Implicit contact and risk constraints | [Scores](../reference/implicit/scores/robot.json) | [implicit](../reference/implicit/) |
| [V23–24](RECURSIVE.md) | Recurrent physics and residuals | [Scores](../reference/recursive/scores/arm24test.json) | [recursive](../reference/recursive/) |
| [V21–22](SPATIAL.md) | Six-degree-of-freedom contact | [Scores](../reference/spatial/scores/arm22test.json) | [spatial](../reference/spatial/) |
| [V19–20](CONSTRAINED.md) | Physics-constrained prediction | [Scores](../reference/constrained/scores/arm20test.json) | [constrained](../reference/constrained/) |
| [V17–18](OBJECT.md) | Object-centric identification | [Scores](../reference/objects/scores/robot.json) | [objects](../reference/objects/) |
| [V16](UNIFIED.md) | Markerless visual feedback | [Scores](../reference/unified/scores/test.json) | [unified](../reference/unified/) |
| [V15](POSE.md) | SE(3) forecasts | [Scores](../reference/pose/scores/test.json) | [pose](../reference/pose/) |
| [V14](GRAPH.md) | Contact graphs | [Scores](../reference/graph/scores/test.json) | [graph](../reference/graph/) |
| [V13](IMPACT.md) | Cascaded collisions | [Scores](../reference/impact/test/scores.json) | [impact](../reference/impact/) |
| [V12](JOINT.md) | Articulated trajectories | [Scores](../reference/joint/test/scores.json) | [joint](../reference/joint/) |
| [V11](MOTION.md) | Hidden joint and mass estimation | [Scores](../reference/motion/test/score.json) | [motion](../reference/motion/) |
| [V9–10](SCENES.md) | Multi-view reconstruction and function tests | [Scores](../reference/scene/test/summary.json) | [scene](../reference/scene/) |
| [V8](WORKSHOP.md) | Container function tests | [Scores](../reference/bay/metrics.json) | [bay](../reference/bay/) |
| [V7](ASSETS.md) | Interactive object collection | [Scores](../reference/assets/catalog/metrics.json) | [assets](../reference/assets/) |
| [V5–6](VISUAL.md) | RGB-D collision prediction | [Scores](../reference/visual/confirm/comparison.json) | [visual](../reference/visual/) |
| [V4](WORLD_MODEL.md) | Multi-object dynamics | [Scores](../reference/world/summary.json) | [world](../reference/world/) |
| [V2–3](FRANKA.md) | Active probing and Franka control | [Scores](../reference/franka/summary.json) | [franka](../reference/franka/) |
| [V1](PROTOCOL.md) | Contact identification | [Scores](../reference/summary.json) | [reference](../reference/) |

## V43 and V44

Both stages were published together in [f6689e0](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/f6689e0). The [continuation score](../reference/steer/learning/scores.json) uses historical actions. The [pilot](../reference/steer/scores/pilot.json) has 48 executions on 12 layouts. The [camera study](../reference/steer/long/evaluation.json) uses 24 recorded worlds. The two pilot manifests record no studio camera, so this stage has no studio MP4.

## Archive check

To check V44 from a full checkout with the project dependencies and C++17 g++ installed, run `python -m steer_lab.audit reference/steer`. The verified replay contains 225 planning decisions and 469 visual updates across both splits. The full V44 controller passed 4/12 trials.

At [7aa84be](https://github.com/LHappyCureall/physical-ai-simulation-lab/tree/7aa84be/reference) the V1–V46 reference tree contained 4,554 files, including 30 MP4s and 115 files under `steer`. To check the release from a full clone, run the following with Python 3.

```sh
python -c "import subprocess; p=subprocess.check_output(['git','ls-tree','-r','--name-only','7aa84be','--','reference']).decode().splitlines(); p=[s for s in p if not s.startswith('reference/return/')]; print(len(p),sum(s.endswith('.mp4') for s in p),sum(s.startswith('reference/steer/') for s in p))"
```

The archive contains the published evidence. Local smoke tests, superseded captures, renderer caches and some original training collections stay in the ignored `runs/` directory. The individual reports list input requirements for retraining. Some studies provide a frozen model and evaluation data without bundling the full training capture.
