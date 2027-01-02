# Physical AI Simulation Lab · 物理仿真实验室

[英文展示站](https://lhappycureall.github.io/physical-ai-simulation-lab/) · [项目主页](../README.md) · [实验索引](EXPERIMENTS.md) · [贡献指南](../CONTRIBUTING.md) · [引用文件](../CITATION.cff) · [MIT 许可](../LICENSE) · [数据和模型的使用范围](REUSE.md)

机器人能否从一次试推估计物体有多重、多难推动？这套实验把 Newton–Krylov 接触求解、可微刚体动力学和机器人世界模型连起来，在 Isaac Sim 里由 Franka 执行并检验预测。

[机械臂视频](../reference/franka/demo.mp4) · [接触试验回放](../reference/franka/inspect.html) · [多物体世界模型回放](../reference/world/replay.html)

## V173–V176 · 制动后如何补推？

**[横向恢复视频](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html?film=side#film)** · [补推重演](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#priority) · [逐帧对照](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#trials) · [结果与失败分析](REGAIN_RESULTS.md) · [复现实验](REGAIN_CONTROL.md) · [离线复核](../examples/v176-review.zip)

V173 预测制动后的剩余距离，V174 估计不同接触方向的横向响应，V175 修正连续推送的旋转偏差，V176 用三轮执行经验训练多阶段动作价值模型。第三推有重复执行的配对证据，其余阶段使用实际执行轨迹估计回报。

同一批 108 个新布局中，V176 与 V148 均通过 53 个，V172 通过 48 个。相对 V172，V176 多通过 5 个布局，邻物越界从 15 次降到 9 次。规划 P95 为 83.65 毫秒。50 条完整轨迹的四步开环旋转误差为 13.31°，另一次允许视觉修正的离线评测为 7.73°。三项目标均未达成，新策略未晋升。

## V169–V172 · Franka 应该什么时候制动？

**[制动实录](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film)** · [第二推取样时序](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=clock#film) · [逐帧对照](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html#braking) · [108 个新布局](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html#trials) · [实测报告](PULSE_RESULTS.md) · [复现实验](PULSE_CONTROL.md) · [离线复核](../examples/v172-review.zip)

V169 根据邻物运动提前限制推送速度，V170 在帧数不变时调整第二推的视觉采样，V171 调节极端旋转预警阈值，V172 用重复执行的收益保守地调整第三推选择。所有版本均在本地 Isaac Sim 验证。

三套控制器在相同的 108 个新布局中运行。V172 和 V168 都通过 59 个，V148 通过 60 个。相比 V168，V172 的邻物越界从 14 次减为 8 次，规划 P95 从 68.63 降至 65.63 ms。四步开环旋转误差为 12.94°，离线允许一次新观测时为 7.15°。新策略未晋升。

## V165–V168 · 改变第三推，后面两步会更好吗？

**[五段视频](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#film)** · [分步回报](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#forks) · [108 组独立配对](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#trials) · [评测报告](CARRY_RESULTS.md) · [复现实验](CARRY_CONTROL.md) · [离线复核](../examples/v168-review.zip)

V165 在 76 个起点各执行两种动作、每种两次，用 304 条物理轨迹分别学习当前推进、后续推进和终局成败。V166 联合调整横向和前进方向的推送量。V167 用历史接触记忆预测极端旋转，并重建暂时被遮挡的物体姿态。V168 把这些模块接入 Franka 闭环控制。

V168 在 108 个新布局中通过 50 个，V148 通过 53 个。新策略未晋升。总体规划 P95 为 70.17 ms。遮挡时平均平面位置误差从 1.25 降到 0.65 mm。四步开环旋转误差为 13.29°，允许一次新观测的离线重启实验为 7.99°。[七个极端案例](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#extremes) 占误差总和的 56%。

## V161–V164 · 第三推换个动作，收益能重复吗？

**[观看 Franka 实录](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?film=joint#film)** · [重复分支](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#forks) · [动作复核](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#impact) · [108 组配对](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#trials) · [评测报告](EVIDENCE_RESULTS.md) · [复现步骤](EVIDENCE_CONTROL.md) · [离线复核](../examples/v164-review.zip)

V161 在 83 个历史起点分别执行两种动作，每种两次。V162 用配对回报学习动作价值和接触风险，第三轮更新未通过验证，保留第二轮策略。V163 在 47 次极端旋转事件中提前识别 44 次，触发 57 次视觉加密，实际多采集 428 帧 RGB-D 图像。

V164 与 V148 在 108 个新布局上均成功 54 次，新增和丢失的成功各 6 次，邻物越界从 14 次降到 11 次。总体规划 P95 为 75.96 ms，第二推仍达 91.47 ms。四步开环旋转误差为 13.77°，允许一次视觉重启的离线预测为 8.58°。新策略未晋升，四个场景的部署测试均继续使用 V148。

单独关闭 V164 的学习回报项后，对 16 个改选动作的起点进行了两轮对照。[West 002](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?replay=west-2#impact) 两次都修正了横向偏差，[West 006](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?replay=west-6#impact) 两次都因欠推失去成功。其余 14 个起点的通过结果没有变化。

## V157–V160 · 学习能让 Franka 的第三推更有效吗？

**[第三推动作改选实录](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)** · [历史分支对比](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#forks) · [同起点动作重演](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#impact) · [108 组独立测试](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#trials) · [评测报告](CHOICE_RESULTS.md) · [复现实验](CHOICE_CONTROL.md) · [离线复核](../examples/v160-review.zip)

[![Isaac Sim 中 V148 和 V160 在 High 019 第三推的实测对比](../reference/choice/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)

**本轮学到的回报改变了 4 次真实下发的第三推动作。** 在相同物理起点关闭学习项后，4 组重演都执行了不同的动作，成败结论均未改变。V157 采集了 174 条物理轨迹，V158 引入自适应置信门槛，V159 用视觉历史修正旋转预测，V160 根据风险在三种反馈模式间切换。

V160 在 108 个新布局中通过 **71 个（65.74%）**，同期 V148 通过 73 个。479 次规划的 P95 为 **71.55 毫秒**。33 条完整序列的四步旋转平均误差为 **11.47°**。候选策略未晋升。[查看四场景视频](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=studio#film)或[核对各场景资格](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#routes)。

## V153–V156 · Franka 什么时候该退回旧策略？

**[观看实测对比](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film)** · [24 对高摩擦分支](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#forks) · [分场景资格判定](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#routes) · [108 组独立测试](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#trials) · [评测报告](STEADY_RESULTS.md) · [复现实验](STEADY_CONTROL.md) · [离线复核](../examples/v156-review.zip)

[![从相同首推开始的 V148 和 V156 实测轨迹](../reference/steady/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film)

**四个场景在资格测试后都沿用 V148。** 为检验学习效果，我们也在每个独立布局上运行了 V156。逐对比较，新增 5 个成功，丢掉 9 个成功，最终通过 **64/108（59.26%）**，同期 V148 通过 68 个。478 次规划的 P95 为 **72.54 毫秒**。默认策略仍为 V46。

第二推有 41 个候选的费用发生变化，初始首选却一次也没变。第三推有 312 个候选通过安全检查，没有一个越过不确定性门槛。可查看[动作评分明细](../reference/steady/scores/credit.json)、[新增成功](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=gain#film)、[退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=loss#film)和[独立的误晋升回滚演练](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#drill)。

## V149–V152 · Franka 下一推该怎么选？

**[横纵向联合补偿](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=joint#film)** · [24 对物理分支](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html#forks) · [108 组独立配对](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html#trials) · [评测报告](BELIEF_RESULTS.md) · [复现实验](BELIEF_CONTROL.md) · [离线复核](../examples/v152-review.zip)

[![Isaac Sim 中 V148 与 V152 在第二推的实测轨迹](../reference/belief/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=joint#film)

**视觉定位更准，闭环成功率却下降了。** 在可见的推送和抬升观测上，RGB-D 递归估计把平均平面位置误差从 0.262 mm 降到 0.108 mm。24 对历史分支用于策略训练和留出检查。在另外 108 个新布局中，V152 通过 **67 个（62.04%）**，同期 V148 通过 74 个。逐对比较，[新增 1 个成功](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=gain#film)，[丢掉 8 个成功](../reference/belief/scores/changes.json)。

472 次规划的 P95 为 **72.14 ms**，单独看第二推是 81.76 ms。对同样 40 条完整四步序列，新旧预测器的平均旋转误差分别为 **14.77°** 和 14.51°。保留 V46 为默认控制器。[查看退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=loss#film)和[四场景实录](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=studio#film)。

## V145–V148 · 怎样复现一次碰撞？

**[提前减速与横向补偿](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=early#film)** · [四种恢复方式](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html#reset) · [108 组配对](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html#trials) · [评测报告](REPEAT_RESULTS.md) · [复现实验](REPEAT_CONTROL.md) · [离线复核](../examples/v148-review.zip)

[![Isaac Sim 中四个场景的 Franka 实录](../reference/repeat/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=studio#film)

从新建的物理场景重放首推关节指令，**36 次固定指令复跑**均逐帧复现连续执行的第二推。重新采集 RGB-D 后，同策略的 12 组复跑成败一致，但每组的物理轨迹都有差异。[查看首次分歧时刻](../reference/repeat/scores/twins.json)。

V148 在 108 个独立新布局中通过 **79 个（73.15%）**，同期重跑的 V144 通过 75 个。规划 P95 从 72.01 ms 降至 **67.66 ms**。34 条完整序列的四步旋转平均误差为 **16.02°**，5 个大误差样本贡献了 61% 的总误差。默认控制器保留 V46。[查看成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=gain#film)和[退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?film=loss#film)。

## V141–V144 · 机械臂能在邻物越界前制动吗？

**[制动与恢复回放](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film)** · [20 个失败起点的分支对比](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?fork=east-17#forks) · [108 组配对](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html#trials) · [评测报告](BRAKE_RESULTS.md) · [复现实验](BRAKE_CONTROL.md) · [离线复核包](../examples/v144-review.zip)

[![East 020 的 RGB-D 预警与 Franka 主动制动](../reference/brake/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?film=peak#film)

[East 020](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html?contact=east-20-2#drift) 第二推中，模型预测邻物位移将达到 20.25 毫米，控制器将前推请求缩短 2.64 毫米。恢复规划改变了下一次接触动作，最终目标仍未到位。本轮将[视觉制动](BRAKE_STOP.md)、[角动量反转学习](BRAKE_SPIN.md)和基于 [60 条物理分支](BRAKE_BRANCHES.md)训练的[风险敏感价值模型](BRAKE_POLICY.md)接入 Franka 闭环控制。

在 Isaac Sim 四个仿真场景的新布局上，V140 与 V144 均通过 **71/108（65.74%）**，3 组改善、3 组退步。邻物越界从 9 次减至 8 次。规划 P95 从 83.75 升至 **86.81 毫秒**。31 条完整序列的[四步旋转误差](BRAKE_WORLD.md)均值从 V139 的 15.77° 降至 **14.93°**，高摩擦场景反而从 14.12° 升至 14.22°。[自动晋升检查](../reference/brake/promotion.json)保留 V46 作为默认策略。测试使用已知形状的新组合。

## V137–V140 · 从推送到抬升，邻物还会移动多远？

**[两版策略对照回放](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film)** · [逐步检查 271 次推送](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#drift) · [108 组配对](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#trials) · [评测报告](PHASE_RESULTS.md) · [复现实验](PHASE_CONTROL.md) · [离线复核包](../examples/v140-review.zip)

[![West 002 中两版 Franka 的对照回放，V140 邻物位移实测峰值达到 36.96 毫米](../reference/phase/peak-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?film=peak#film)

[Low 017](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?contact=low-17-2&moment=3#drift) 中，推送结束时邻物位移为 15.61 毫米，抬升时增至 22.89 毫米，越过 20 毫米的限制。我们用[接触动力学模型](PHASE_CONTACT.md)预测三个物体从推送、抬升到静止的位置，将[风险校准](PHASE_RISK.md)、[三轮安全约束离线强化学习](PHASE_POLICY.md)和[旋转反转估计](PHASE_SPIN.md)接入具有自适应搜索深度的 Franka 闭环 MPC。

在 Isaac Sim 的 108 个新布局中，V140 联合成功 **69/108**，V136 为 **64/108**。10 组从失败变为成功，5 组从成功变为失败。V140 规划 P95 为 **67.46 毫秒**。邻物越界从 13 次降到 10 次，但这 10 次动作的[预测峰值](PHASE_EFFECTS.md)都低于 20 毫米。

在 32 条完整四步序列上，[旋转误差](PHASE_WORLD.md)均值为 **16.53°**，95% 区间为 11.83° 至 22.28°。旧模型 V135 在同样的输入上为 17.54°。6 次超过 30° 的误差都出现在高摩擦场景。[自动晋升检查](../reference/phase/promotion.json)保留 V46 作为默认策略。测试覆盖四个仿真场景中的新布局与已知形状的新组合，使用标定后的 RGB-D 相机。

## V133–V136 · 第三推偏移 4 毫米，会发生什么？

**[三路视频对照](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=branch#film)** · [24 组固定起点](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#branches) · [9 次学习动作](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#drift) · [108 组配对](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#trials) · [评测报告](PIVOT_RESULTS.md) · [复现实验](PIVOT_CONTROL.md) · [离线复核包](../examples/v136-review.zip)

[![从第二推结束后的同一状态分出三次 Franka 实测](../reference/pivot/branch-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=branch#film)

恢复第二推结束时的测量状态，保持第三推的起点和时长不变，对照原动作与左右各偏移 4 毫米的结果。24 个历史起点里，原动作失败 8 次，只有 1 次能靠偏移挽回。用 [72 条物理分支](PIVOT_BRANCHES.md)拟合横向响应，结合实际执行回报做三轮离线策略更新与经验回放。

在四个场景的 108 个独立布局上，V136 联合成功 **74/108**，V132 为 **75/108**。规划 P95 从 64.26 降至 **61.23 毫秒**。两版目标到位次数相同，V136 的邻物越界总数多一次。[High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html?film=high#drift) 中，模型预测邻物最大位移为 9.37 毫米，抬升时实测达到 27.16 毫米。

[多假设角动量预测](PIVOT_WORLD.md)在同一批 30 条完整四步轨迹上，将旋转误差均值从 17.23° 降到 **16.13°**，95% 区间上界为 23.77°。[晋升检查](../reference/pivot/promotion.json)保留 V46 作为默认策略。实验使用 Isaac Sim 中的已标定 RGB-D 相机和分色桌面物体。

## V129–V132 · 机械臂挡住目标时，第二个视角能补回多少信息？

**[看双视角演示](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film)** · [新增成功](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=action#film) · [退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=regression#film) · [逐步查看 108 对轨迹](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#trials) · [实验报告](FOCUS_RESULTS.md) · [复现说明](FOCUS_CONTROL.md) · [离线复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v132-review.zip)

[![Franka 接触前的俯视和斜视双相机记录](../reference/focus/vision-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film)

在[东向布局 005 的第二推](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?layout=east-5&push=2#vision)中，俯视相机未能识别三个物体的位姿。斜视相机在同一物理时刻补回了全部三个位姿。108 对测试让两种控制器从同一次实际首推后的状态分别继续操作。V132 在 308 次接触前检查中补回 339 个位姿，推送和抬升反馈中又补回 2808 个。

| 同一批 108 个新布局 | 联合成功 | 邻物越界 | 第二推 P95 | 全部规划 P95 |
|---|---:|---:|---:|---:|
| V128 | 66（61.11%） | 14 | 111.21 ms | 96.63 ms |
| V132 | 59（54.63%） | 15 | 95.68 ms | 80.69 ms |

V132 新增 7 次成功，同时有 14 次退步，精确配对检验 *p* = 0.189。有 24 个布局的邻物未越界，但目标因横向偏差为主而失分。计时包含接触前决策，图像配准、渲染、伺服和运动另计。[策略更新](FOCUS_EFFECTS.md)在固定候选集上只改变了 3 次早期提案。

在使用同一批执行动作的 42 条完整序列上，四步平均旋转误差从 16.28° 变为 16.51°。[V131](FOCUS_WORLD.md) 预计超过 30° 的误差有 7.81 次，实测 8 次。自动晋升未通过，默认保留 V46。另见[重复首推](FOCUS_PROBE.md)、[离线持续强化学习](FOCUS_POLICY.md)、[旋转模型训练](FOCUS_TRAINING.md)和[六项消融](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#checks)。

## V125–V128 · Franka 能在碰到邻物之前撤退吗？

**[配对视频](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=action#film)** · [退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=regression#film) · [撤退换点](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retry#film) · [逐帧查看 RGB-D](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision) · [独立评测](DESCENT_RESULTS.md) · [复现实验](DESCENT_CONTROL.md#reproduce) · [离线核算包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v128-review.zip)

[![同一初始布局下的 Franka 控制对照](../reference/descent/action-pair.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=action#film)

在[历史碰撞现场](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#sweep)，水平推送开始前 175 毫秒，邻物就已越过 20 毫米位移限制。V128 沿机械臂预测轨迹计算三维扫掠体，把倾覆风险与旋转不确定性计入动作选择，并在下降途中用 RGB-D 和关节读数复查。在 Low 021 的第三推，Franka 撤退换点后，预计间隙从 1.89 毫米增至 14.81 毫米。两种策略都通过了这个布局。

| 同一组 108 个新布局 | 联合通过 | 邻物越界 | 规划 P95 |
|---|---:|---:|---:|
| V124 | 73（67.59%） | 12 | 73.20 毫秒 |
| V128 | 60（55.56%） | 18 | 89.62 毫秒 |

V128 新增通过 3 个，退步 16 个，配对精确检验 *p* = 0.004。共撤退 4 次，实际执行替代动作 4 次。规划计时包含下降复核决策和换点搜索，不含图像配准、渲染、伺服与运动。在相同的 33 条完整动作序列上，[四步旋转误差](DESCENT_WORLD.md)从 20.05° 变为 18.89°。本轮三项目标均未达到，默认策略保留 V46。

在同一个历史起点的 [21 次毫米级下降扫描](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#boundary)中，实测发生 14 次接触，直线路径预警 5 次，三维扫掠体预警 13 次。独立对照组的非首推下降中没有发生接触，仍无法估计新场景的检出率。V128 的 18 次邻物越界中，15 次始于推送，3 次始于抬升。

还可以查看[24 对实跑分支的学习结果](DESCENT_LEARNING.md)、[不同间隙阈值下的漏报和误报](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#shadow)以及[六组物理消融](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#controls)。[单独的撤退演练](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retreat#film)采用历史起点，不计入独立测试成绩。

## V121–V124 · Franka 能提前发现碰撞风险吗？

**[成功案例 East 008](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=action#film)** · [8 倍慢放倾覆过程](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=tip#film) · [退步案例 East 015](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?film=regression#film) · [108 对独立布局](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#trials) · [完整评测](GUARD_RESULTS.md) · [复现步骤](GUARD_CONTROL.md#reproduction) · [离线复核包](../examples/v124-review.zip)

在 East 008，两个控制器都把目标推入 10 毫米容差范围。V120 使邻物移动了 29.11 毫米，V124 将位移控制在 13.78 毫米，最终目标误差为 1.33 毫米。另一个布局 East 015 则出现了退步。[交互实验](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#early)可以查看第二、第三推的候选动作和风险评分。

| 本轮 108 个新布局 | 联合成功 | 第三推结束时累计超限 | 全程超限 | 规划 P95 |
|---|---:|---:|---:|---:|
| V120 | 67（62.04%） | 14 | 18 | 69.93 毫秒 |
| V124 | 70（64.81%） | 13 | 19 | 71.87 毫秒 |

12 个布局从失败转为成功，9 个从成功转为失败。配对精确检验 *p* = 0.664，尚未证实稳定提升。规划计时不含视觉采集和执行。在 V124 的 30 条完整轨迹上，以相同指令比较[旋转预测](GUARD_WORLD.md)，四步平均误差从 14.04° 升至 14.52°。默认策略继续使用 V46。

[40 组物理重演](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#learning)用于学习早期动作的长期回报。固定可行候选集后，移除[配对策略更新](GUARD_LEARNING.md)会改变 201 次早期动作中的 8 次。实际预警只识别了 13 次早期超限中的 1 次。[调节预警阈值](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#thresholds)可以回算漏报与额外预警数量，不改变已执行的轨迹。

## V117–V120 · 只剩两推，Franka 如何选择？

**[第五推改了多少](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?film=action#film)** · [退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?film=regression#film) · [108 对独立测试](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#trials) · [评测报告](FINALE_RESULTS.md) · [复现步骤](FINALE_CONTROL.md#reproduction) · [离线复核包](../examples/v120-review.zip)

在 West 001，Franka 第四推先移开邻物。新一帧 RGB-D 让第五推的指令终点改变了 9.24 毫米，目标最终距终点 7.22 毫米。本轮有 11 次选择了双推计划，其中 8 次执行到第五推，全部根据新观测修订了指令。

| 本轮 108 个新布局 | 联合成功 | 邻物超限 | 规划 P95 |
|---|---:|---:|---:|
| V116 | 64（59.26%） | 14 | 65.85 毫秒 |
| V120 | **72（66.67%）** | 15 | **64.23 毫秒** |

12 个布局由失败转为成功，另有 4 个由成功转为失败，净增 7.41 个百分点。配对精确检验 *p* = 0.077，提升仍需复验。成功率未超过 75%，单独的晋升考核也出现退步，默认策略保留 V46。规划计时不含相机采集和机械臂执行。

可逐一查看 [34 组物理分支重演](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#learning)，了解[长期回报](FINALE_VALUE.md)如何进入动作选择。在相同指令下，[三维角动量模型](FINALE_WORLD.md)将 27 条完整轨迹的四步旋转误差均值从 13.60° 降至 13.07°。有两条误差仍超过 50°，[逐步回放](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#forecast)可对比刷新观测后的预测。

## V113–V116 · Franka 能否提前恢复？

**[第四推到位](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=action#film)** · [控制退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=regression#film) · [第三推提前恢复](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?film=retry#film) · [108 对交互实验](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#trials) · [评测报告](RESERVE_RESULTS.md) · [复现步骤](RESERVE_CONTROL.md#reproduction) · [离线复核包](../examples/v116-review.zip)

[剩余动作模型](RESERVE_REACH.md)在第三、第四推预测完成任务的可能性。进度不足时，控制器会加入新接触动作。接触求解器为抬升后的邻物运动预留余量，机械臂在推送和抬升期间以 15 或 30 Hz 请求 RGB-D 反馈。可以在[实验页](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#release)拖动时间轴查看两侧邻物的实测位移，切换三种角动量假设。

| 本轮 108 个新布局 | 联合成功 | 邻物超限 | 规划 P95 |
|---|---:|---:|---:|
| V112 | 72（66.67%） | 14 | 73.92 毫秒 |
| V116 | **74（68.52%）** | **10** | **71.94 毫秒** |

V116 挽回 8 个布局、丢掉 6 个。成功率差值的配对 95% 置信区间为 −4.63 至 +8.33 个百分点。11 次提前接触中有 10 次达到了当前动作的进度要求，最终只有 4 次联合成功。[旋转预测](RESERVE_WORLD.md)在 23 条完整四步序列上的平均误差为 14.68°。成功率和旋转精度未通过晋升条件，保留 V46 为默认策略。下方上一轮的 V112 成绩使用了另一批布局。

## V109–V112 · Franka 能从无可行轨迹的困境中恢复吗？

**[看 V112 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=action#film)** · [看 V46 获胜案例](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=regression#film) · [补推与越界](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=retry#film) · [逐步查看 108 对实验](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials) · [评测报告](RESCUE_RESULTS.md) · [复现流程](RESCUE_CONTROL.md#reproduction) · [离线复核包](../examples/v112-review.zip)

当常规搜索找不到符合位移约束的轨迹，Franka 会从不同方向尝试短距离补推。模型从历史 RGB-D 观测和推力冲量估计角动量，根据预测风险调整搜索预算和视觉刷新频率。仍限制最多五推，目标终点误差不超过 10 毫米，两侧邻物全程位移不超过 20 毫米。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越界 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 65/108（60.19%） | 13 | 90.57 ms |
| V112 | 76/108（70.37%） | 15 | 74.08 ms |

V112 相对 V46 新增 17 次成功、失去 6 次成功，净提升 10.19 个百分点，配对 95% 区间为 +1.85 至 +18.52 个百分点。469 次规划中有 467 次低于 100 毫秒。4 次[短距离补推](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=retry#film)均缩短了即时距离，但所在的 4 个布局最终都未通过。总体提升来自其他布局。

[四步开环旋转误差](RESCUE_WORLD.md)均值为 12.70°，完整轨迹仅 29 条，未达到至少 30 条且均值的 95% 置信区间上限低于 10° 的稳定性要求。邻物越界次数也增加了 2 次，**默认策略保留 V46**。本轮使用已知形状的新组合，未测试完全陌生的形状。

## V105–V108 · Franka 什么时候应该回退？

**[看 V108 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?film=action#film)** · [看 V46 获胜案例](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?film=regression#film) · [逐步查看 108 对实验](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#trials) · [评测报告](ANCHOR_RESULTS.md) · [复现流程](ANCHOR_CONTROL.md#reproduction) · [离线复核包](../examples/v108-review.zip)

探测后，Franka 从 RGB-D 估计学习动作能否通过接触求解器复核。若估计概率较低，就恢复全部常规候选。机器人还会根据上一推的旋转不确定性，调整下一次搜索预算和视觉反馈频率。四类场景采用独立布局和已有形状的新组合。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越界 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 74/108（68.5%） | 9 | 87.72 ms |
| V108 | 69/108（63.9%） | 12 | 66.52 ms |

V108 的 467 次规划均低于 100 毫秒。25 个布局触发了[回退](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html#forks)。对照 V46，6 个布局由失败转为成功，11 个由成功转为失败。联合成功率变化为 −4.63 个百分点，配对 95% 区间为 −12.04 至 +2.78 个百分点。**默认策略保留 V46。**

[离线复核](ANCHOR_CONTROL.md#what-did-the-fallback-exclude)发现，25 次回退中有 22 次仍存在可行的学习动作。重新放开候选后有 17 次决策发生变化。在另选的 12 对物理重演中，恢复常规候选成功 6 次，放开学习候选成功 7 次。

31 条完整轨迹的[四步开环旋转误差](ANCHOR_WORLD.md)均值为 16.63°，V102 和 V106 保留两位小数时结果相同，未达到 10° 目标。若改为第四推前重新观测，只预测剩余两步，同一批轨迹的终点旋转误差为 3.31°。

## V101–V104 · Franka 能从执行结果中学会推哪里吗？

**[看学习动作成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?film=action#film)** · [看退步案例](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?film=regression#film) · [逐步查看 108 对实验](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#trials) · [评测报告](VECTOR_RESULTS.md) · [复现流程](VECTOR_CONTROL.md#reproduction) · [离线复核包](../examples/v104-review.zip)

探测后，策略为目标物和邻物生成第二推。GPU 对每个动作并行预测 5 种响应，接触求解器复核候选轨迹，Franka 执行第一条命令，再依据 RGB-D 反馈重新规划。四类场景采用独立布局和已有形状的新组合。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越界 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 64/108（59.3%） | 16 | 90.10 ms |
| V104 | 59/108（54.6%） | 22 | 68.03 ms |

V104 的 470 次规划全部低于 100 毫秒。Franka 在 46 个布局执行了生成的第二推。相对 V46，13 个布局由失败转为成功，18 个由成功转为失败。联合成功率变化的配对 95% 区间为 −14.81 至 +5.56 个百分点。默认策略保留 V46。

[正负角动量双假设模型](VECTOR_WORLD.md)在 29 条完整四步轨迹上的平均旋转误差为 14.15°，高于 10°，样本量也少于稳定性检验要求的 30 条。[训练分支](VECTOR_LEARNING.md)和[独立复演](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#forks)单独统计。

## V97–V100 · 第二推应该先推哪个物体？

**[看 V100 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?film=action#film)** · [看 V46 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?film=regression#film) · [查看 108 个配对布局](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#trials) · [同状态分支重演](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#forks) · [实验报告](TANDEM_RESULTS.md) · [复现步骤](TANDEM_CONTROL.md#reproduction) · [离线复核包](../examples/v100-review.zip)

第一推探测后，Franka 需要决定先移开邻物还是直接推目标。V100 利用仿真分支执行经验预测第二推之后的任务结果，结合角动量传递与旋转风险，联合优化横纵向误差及邻物全程位移。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越限 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 67/108（62.0%） | 21 | 97.71 毫秒 |
| V100 | 65/108（60.2%） | 18 | 103.58 毫秒 |

联合成功要求最终目标误差不超过 10 毫米，两个邻物全程偏移均不超过 20 毫米。计时包含拒绝和提前停止，不含相机采集与机械臂执行。四步旋转误差在 41 个完整窗口上的均值为 **12.63°**，95% 区间为 9.15°–16.44°。旋转预测的 90% 区间覆盖了 38/41 个结果，V95 覆盖 34/41 个。邻物最大位移平均下降 1.39 毫米。V100 独有 8 次成功，V46 独有 10 次成功，成功率变化的 95% 区间为 −9.26 至 +5.56 个百分点。默认策略仍为 V46。

## V93–V96 · 侧推能否纠正横向偏差？

**[看 V96 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?film=action#film)** · [看 V46 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?film=regression#film) · [查看 108 个配对布局](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#trials) · [同状态分支重演](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#forks) · [实验报告](LATERAL_RESULTS.md) · [复现步骤](LATERAL_CONTROL.md#reproduction) · [离线复核包](../examples/v96-review.zip)

V96 从第三推开始增加侧推与斜推动作。通过五组物理参数验证的候选，由预测横偏、旋转不确定性和仿真分支执行回报共同评分。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越限 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 66/108（61.1%） | 16 | 83.24 毫秒 |
| V96 | 71/108（65.7%） | 16 | 89.99 毫秒 |

联合成功要求最终目标误差不超过 10 毫米，两个邻物全程偏移均不超过 20 毫米。计时包含拒绝和提前停止，不含相机采集与机械臂执行。四步旋转误差在 37 个完整窗口上的均值为 **12.57°**，95% 区间为 8.66°–16.65°。平均绝对横偏由 9.35 降到 7.26 毫米。V96 单独通过 12 个布局，V46 单独通过 7 个。成功率变化的 95% 区间为 −2.78 至 +12.04 个百分点。默认策略仍为 V46。

## V89–V92 · 第四推能否为第五推留下可达的终点？

**[看 V92 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=action#film)** · [看 V46 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=regression#film) · [查看 108 个配对布局](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#trials) · [同状态分支重演](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#forks) · [实验报告](RELAY_RESULTS.md) · [复现步骤](RELAY_CONTROL.md#reproduction) · [离线复核包](../examples/v92-review.zip)

V92 沿用 V46 的试探动作和接触求解器，预测接触后邻物的位移、目标的旋转和最后一推的可达性，并从执行回报中学习动作评分。所有候选都没通过验证时，Franka 会在原有五推预算内搜索更短的动作。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越限 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 73/108（67.6%） | 14 | 79.64 毫秒 |
| V92 | 67/108（62.0%） | 18 | 91.42 毫秒 |

联合成功要求最终目标误差不超过 10 毫米，两个邻物全程偏移均不超过 20 毫米。计时包含拒绝和补搜，不含相机采集与机械臂执行。四步旋转误差在 29 个完整窗口上的均值为 **16.10°**，95% 区间为 9.85°–23.86°。V92 单独通过 6 个布局，V46 单独通过 12 个。四步旋转误差中位数为 7.53°，但最差两个布局都超过 69°。默认策略仍为 V46。

## V85–V88 · 第二推会带动邻物吗？提前停车后还能补救吗？

**[看 V88 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=action#recovery)** · [看 V46 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html?film=regression#recovery) · [查看 108 个配对布局](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#atlas88) · [实验结果](RECOVERY_RESULTS.md) · [复现步骤](RECOVERY_REPRODUCE.md) · [离线复核包](../examples/v88-review.zip)

Franka 最多推五次，含第一次试探。联合成功要求目标最终误差不超过 10 毫米，两个邻物全过程偏移都不超过 20 毫米。V85 在第二推前估计越限风险，V86 学习旋转反转并修正角冲量平衡，V87 从 13 对仿真重演中学习实际回报，V88 在四种未见目标形状上测试闭环控制。

| Isaac Sim · 108 个配对布局 | 联合成功 | 邻物越限 | 规划 P95 |
|---|---:|---:|---:|
| V46 | 66/108（61.1%） | 9 | 92.67 毫秒 |
| V88 | 52/108（48.1%） | 14 | 87.57 毫秒 |

V88 新赢 5 个布局，丢掉 19 个。在线风险模型按 20% 阈值预警时，漏掉了全部 6 次第二推越限。单独评测的[物体碰撞模型](RECOVERY_LEARNING.md#second-push-contact)检出 73 次接触中的 70 次，其中多数接触未导致越限。四步旋转误差在 50 个完整窗口上的均值为 **10.17°**，95% 区间为 7.16°–13.91°。两种策略在单独的 12 个晋升布局上均通过 5 个，[自动晋升规则](RECOVERY_CONTROL.md#promotion)保留 V46。计时包含拒绝动作和停车决策，不含图像采集与机械臂执行。

## V81–V84 · 推多远才不会带动旁边的物体？

**[看 V84 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=action#bound)** · [看 V46 成功案例](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html?film=regression#bound) · [逐推对比](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#bound) · [复现步骤](BOUND_REPRODUCE.md) · [离线复核包](../examples/v84-review.zip)

在四种全新目标形状、108 个配对布局上，Franka 最多推五次，含第一次试探。联合成功要求目标距终点不超过 10 毫米，两个邻物在整个过程中都不偏离初始位置超过 20 毫米。仿真以 240 Hz 记录运动。

| [配对测试](BOUND_RESULTS.md) | 联合成功 | 邻物超限 | 全部规划调用 P95 |
|---|---:|---:|---:|
| V46 基线 | 46/108 | 20 | 110.42 毫秒 |
| V84 实验组 | 36/108 | 24 | 89.45 毫秒 |

**保留 V46 为默认控制器。** V84 挽回了 10 个布局，也失去了 20 个原本成功的布局。计时包含试探和停车决策，不含视觉采集和机械臂执行。[24 次超限中有 15 次始于第二推](BOUND_CONTROL.md)。第四推后仍需推进的 52 个布局中，新模型筛掉了旧模型认为可以完成的 29 个，这 29 个在实际闭环中均未成功。

对同一批候选重新打分，[V82 旋转模型](BOUND_WORLD.md) 相对 V78 改变了 284 条指令中的 6 条，39 个完整四步窗口的旋转误差为 9.52°，V78 为 9.55°。[V83 回报模型](BOUND_LEARNING.md) 相对 V79 改变了 1 条指令。可查看[新旧指令的配对重演](BOUND_CONTROL.md#checkpoint-interventions)和[48 次推距实验](BOUND_CONTROL.md#physical-range-test)。

## V77–V80 · 世界模型什么时候改变了 Franka 的动作？

[视频与交互式动作对照](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) · [完整报告](DRIVE_RESULTS.md) · [复现步骤](DRIVE_REPRODUCE.md) · [离线核验包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v80-review.zip)

五推包含试探动作。目标最终误差要在 10 毫米内，两件邻物在整个过程中都不能离初始位置超过 20 毫米。108 个全新布局中，**V80 通过 54 个，V46 通过 57 个**。V80 新增成功 13 个，失去 16 个，越界由 24 次减至 17 次。联合成功率没有达到 65%–70%。独立的 12 组资格测试未通过，默认策略保留 V46。

| 阶段 | 结果 |
|---|---|
| [V77 最大有效推距与反向可达性](DRIVE_CONTROL.md) | 在 232 次符合条件的目标推送中，平均绝对误差从 13.81 降至 8.00 毫米。另用 [48 次匹配推送](DRIVE_CONTROL.md#physical-range-test) 检验距离上限。 |
| [V78 碰撞角动量与旋转衰减](DRIVE_WORLD.md) | 28 段完整四步序列的平均旋转误差为 **14.80°**，V74 为 15.10°。差值的 95% 区间跨零，未达到低于 10° 的目标。 |
| [V79 长期回报学习](DRIVE_LEARNING.md) | 20 对历史失败分支中，改推后有 12 对更接近目标，两组各成功 1 次。固定候选时，两轮在线更新均未改变首条指令。 |
| [V80 风险约束 MPC](DRIVE_RESULTS.md) | 469 次规划调用的 P95 为 **93.33 毫秒**，仅统计搜索为 100.52 毫秒。最慢一次为 4.04 秒，不含感知与机械臂运动。 |

将实际发出的 281 条试探后指令与相同候选集的重新评分结果比较，同时移除推距评分和学习得到的姿态修正会改变 34 条指令。单独移除姿态修正改变 20 条，只将 V78 换回 V74 则是 0 条。另在 12 个布局上实际运行五套控制器。完整策略通过 6 个，去掉姿态修正通过 7 个，去掉推距模块或 V79 各通过 6 个，去掉风险项通过 5 个。

**最多能安全地推多远？** 额外试验中，模型预测最大推距的误差从 17.66 降至 7.24 毫米，但它选出的最远推法在 12 个起点中有 11 个导致邻物越界。闭环主测中，第四推后仍待完成的 40 个布局里，模型认为 39 个有机会到位，实际只救回 13 个。

[West 026 · V80 成功](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#drive) · [East 005 · V80 退步](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#drive) · [六段视频与选择规则](DRIVE_VIDEO.md)

两个案例按结果选取，由记录的仿真状态重渲染。West 026 的 V46 首推冲量异常，不能将这次胜负单独归因于第四推动作。

## V73–V76 · 明明能接触目标，为什么最后还是推不到位？

[108 组配对与接触方向交互图](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage) · [评测报告](STAGE_RESULTS.md) · [复现实验](STAGE_REPRODUCE.md) · [离线核验包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v76-review.zip)

Franka 最多推五次，含第一次试探。目标终点误差不得超过 10 毫米，两个邻物在任一物理时刻的位移都不得超过 20 毫米。V73 从最后一推倒推第三、第四推的中间位置，允许先小幅移开邻物。V76 根据剩余动作、障碍物间距和摩擦估计调整搜索量，每推后重新观测。

| 策略 | 前四推内通过 | 最终通过 | 邻物越界 | 提前接触 | 全部规划 P95 | 第五推搜索 P95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 51 | 66/108 | 16 | 15 | 117.13 毫秒 | 117.08 毫秒 |
| V76 | 44 | 64/108 | 17 | 0 | 103.36 毫秒 | 83.24 毫秒 |

**V76 联合成功率为 59.26%。** 最后一推挽回 20 组，V46 挽回 15 组。两者的起点不同，若只看第四推结束时双方都未越界且仍需补救的 32 组，各自挽回 10 组。总体上 V76 独赢 10 组、独输 12 组，成功率差为 −1.85 个百分点，95% 区间为 −10.19 至 +6.48。独立资格测试未通过，默认控制器保留 V46。

先看[第三推移开邻物后成功的 East 014](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#stage)，再看[第四推后 35 个方向与偏移组合都能接触、依然失败的 High 008](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#stage)。East 014 第三推下降阶段就碰到了红色邻物。表中的提前接触仅统计开局探测。这两段根据执行轨迹重渲染，[另四段](STAGE_VIDEO.md)来自仿真现场相机。在[接触分析页](STAGE_CONTROL.md)可核对每个接触方向的预测与后续 RGB-D 观测。

**第五推的瓶颈在哪里？** V76 待补救的 49 组都存在几何上可接触的方向，但仅 19 组有可行轨迹预测能进入目标区。[17 组沿最后接近方向明显欠推的案例](STAGE_CONTROL.md#was-the-fifth-push-too-short)都没有这样的候选。另 12 组消融中，完整策略和移除新增反向规划的策略通过了相同的 4 组。

[V74](STAGE_WORLD.md) 联合优化三维多点接触与角动量残差。45 个完整四步样本中，平面位置误差从 14.91 降至 14.03 毫米，三维旋转平均误差从 14.98° 升至 15.23°，中位数为 8.20°。[V75](STAGE_LEARNING.md) 的两轮策略更新改善了整体回报预测，在相同候选集上仅改变 314 次决策中的 2 次。

下载离线核验包后，运行 `python v76-review.zip --csv pairs.csv` 可核对 216 次主测试和 60 次消融执行。解压后打开 `inspect.html` 可离线查看轨迹。

## V69–V72 · 规划更快，为什么第五推反而更难成功？

[108 组配对与 16 组分支交互回放](https://lhappycureall.github.io/physical-ai-simulation-lab/#cycle) · [完整结果](CYCLE_RESULTS.md) · [复现实验](CYCLE_REPRODUCE.md) · [离线复核包](../examples/v72-review.zip)

V69–V70 让接触冲量、神经残差和姿态修正参与多步反向传播。可微部分是[平面摩擦接触层](CYCLE_WORLD.md)，原六自由度求解器提供冻结的预测轨迹。V71 从真实仿真分支生成动作并学习长期回报，两轮更新中首次回滚，第二次保留。V72 用 GPU 并行筛选，再由 CPU 接触求解器复核，执行下一推后用 RGB-D 重新规划。

| 四种未见目标形状，108 个新布局 | 第四推结束时通过 | 最终联合成功 | 提前接触 | 邻物越界 | 全部调用 P95 |
|---|---:|---:|---:|---:|---:|
| V46 | 50 | **68/108** | 13 | 18 | 109.40 毫秒 |
| V72 | 49 | 57/108 | **0** | **15** | **77.25 毫秒** |

目标物终点误差需不超过 10 毫米，两邻物在整个过程中位移均不得超过 20 毫米。V72 联合成功率为 52.78%，比 V46 少成功 11 组。V72 第五推挽回 8 组，V46 挽回 18 组。独立资格测试保留 V46 作为默认策略。V72 计入全部 488 次规划调用，含探测和停止判断，其中 2 次超过 100 毫秒。计时不含采图和执行动作。

四步误差使用试探后实际执行了四推的 37 组轨迹，从同一个初始观测开环预测。完整三维姿态平均误差由 11.67° 升至 12.31°，中位数 7.64°，有 20 组低于 10°。详见[逐步误差](../reference/cycle/rollout.json)与[末推诊断](CYCLE_FINISH.md)。

[现场成功片段](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=high#cycle) · [West 014 改善](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#cycle) · [West 000 退步](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#cycle) · [拍摄与选片方法](CYCLE_VIDEO.md)

下载后运行 `python v72-review.zip`，可仅用 Python 标准库核对 216 次主测试与 60 次消融执行。解压后打开 `inspect.html` 可离线浏览。

## V65–V68 · 第四推如何给第五推留出空间？

**[108 对逐推对比和 13 组实测分支](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork)** · [评测和消融](FORK_RESULTS.md) · [控制器设计](FORK_CONTROL.md) · [复现步骤](FORK_REPRODUCE.md) · [离线复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v68-review.zip)

Franka 在第四推预测不同接触方向会给第五推留下哪些选择，末推前重新读取 RGB-D，压缩候选并用隐式接触求解器复核。独立测试引入 4 种新目标形状。联合成功要求目标最终误差不超过 10 毫米，两个邻物分别在全程保持 20 毫米以内的位移。

| 控制器 | 第四推后成功 | 最终成功 | 邻物越界 | 探测提前接触 | 第五推 P95 | 全部搜索 P95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 47 | 60/108 | 14 | 4 | 117.84 毫秒 | 118.65 毫秒 |
| V68 | 38 | 63/108 | 20 | 0 | **70.77 毫秒** | 109.39 毫秒 |

V68 的 49 次第五推搜索全部低于 100 毫秒，耗时不含感知和机械臂执行。联合成功率 58.33%，距离 65% 差 8 对。配对差为 +2.78 个百分点，95% 区间为 −5.56 至 +11.11 个百分点。独立晋升检验继续保留 V46。

[13 对历史失败分支](FORK_BRANCH.md)均未挽回成功。[旋转修正](FORK_ROTATION.md)使单步偏航误差从 5.44° 降至 5.40°，四步误差从 13.40° 增至 14.20°。[两轮持续学习](FORK_LEARNING.md)通过了历史保持检查，但固定候选后替换更新前后的权重，只改变了 317 次决策中的 1 次。

[现场录像](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=low#fork) · [West 005 胜出](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#fork) · [High 002 退步](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#fork) · [选片依据](FORK_VIDEO.md)

## V61–V64 · 首推避开提前碰撞后，第五推还有解吗？

**[六段视频与 108 对逐推回放](https://lhappycureall.github.io/physical-ai-simulation-lab/#clearance)** · [主测和消融](CLEARANCE_RESULTS.md) · [复现步骤](CLEARANCE_REPRODUCE.md) · [离线复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v64-review.zip)

Franka 在 Isaac Sim 中根据 RGB-D 估计首推下压间隙，最后两推增加接触角度，并用长期回报、策略分数和终局成功概率给候选排序。测试使用四种未参与训练的目标形状和四组桌面条件。每对从相同布局开始，目标最终误差须在 10 毫米以内，两个邻物各自在全过程中的位移均不得超过 20 毫米。

| 控制器 | 首推提前接触 | 第四推后成功 | 第五推挽回 | 最终成功 | 邻物越界 | 规划 P95 |
|---|---:|---:|---:|---:|---:|---:|
| V46 | 6 | 49 | 15 | 64/108 | 19 | 121.33 毫秒 |
| V64 | 0 | 54 | 10 | 64/108 | 18 | 93.33 毫秒 |

两者联合成功率均为 **59.26%**，距离 65% 还差 7 对。V64 总体规划耗时达标，单看第五推 P95 仍为 109.37 毫秒。计时不含视觉采集和机械臂执行。[同状态重算](CLEARANCE_CONTROL.md)发现，第五推通过约束的候选从 156 个增至 215 个，但能预测命中的仍是同样的 11/35 个状态。

我们从 [16 条失败轨迹](CLEARANCE_BRANCH.md)分别执行两种后续动作，另做两轮自主探索。[历史表现检查](CLEARANCE_LEARNING.md)触发两次回滚，独立晋升测试保留 V46。被拒模型另在 [12 个消融布局](CLEARANCE_SHADOW.md)上实跑。查看[首推压力测试](CLEARANCE_STRESS.md)、[V64 胜出回放](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#clearance)和 [V64 退步回放](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#clearance)。固定候选后，单独移除终局概率项，301 次已执行决策均未改选。

## V57–V60 · 只剩两推时，先挪障碍物还是直接推目标？

**[六段演示和 108 对逐推记录](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget)** · [主测与消融](BUDGET_RESULTS.md) · [复现方法](BUDGET_REPRODUCE.md) · [离线复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v60-review.zip)

在 Isaac Sim 中恢复 [12 条失败轨迹](BUDGET_BRANCH.md)，从同一状态分别执行原动作和备选动作。[价值与策略网络](BUDGET_LEARNING.md) 用实际回报训练，Franka 自主探索两轮后重新评估。固定观测和物理筛选结果，去掉这两项学习评分会改变 294 次探测后出手中的 25 次。

四组未见目标形状共 108 对新布局。V60 联合成功 **62/108（57.41%）**，距 65% 还差 9 局，搜索 P95 为 **79.75 毫秒**，计时不含感知和机械臂运动。V46 成功 67 局，搜索 P95 为 109.54 毫秒。配对结果新增成功 7 局、丢失 12 局。独立资格测试保留 V46。

两者第四推后都成功 51 局。V46 第五推救回 16 局，V60 救回 11 局。V60 实际执行的 35 次第五推中，有 20 次未越界却未命中，且通过物理筛选的候选里没有一个预计能命中。[逐推分析](BUDGET_CONTROL.md) 还区分了提前停止和执行偏差。[首推审计](BUDGET_PROBE.md) 发现 8 对布局在探测下压时提前接触，全数保留在主测中。

另取 8 个独立布局做五组消融。完整策略成功 4 局，去掉预算项后成功 6 局，去掉策略评分或换回探索前的网络各成功 5 局，扩大搜索后成功 4 局且 P95 升至 116.24 毫秒。这组小样本尚未证明学习组件能提高闭环成功率。

[高摩擦现场录像](../reference/budget/high-pair.mp4) · [West 018 改善回放](../reference/budget/action-pair.mp4) · [High 007 退步回放](../reference/budget/regression-pair.mp4) · [录像说明](BUDGET_VIDEO.md)

## V53–V56 · 第四推能否为第五推留出空间？

**[观看实测和逐推对照](https://lhappycureall.github.io/physical-ai-simulation-lab/#terminal)** · [主测与消融](TERMINAL_RESULTS.md) · [训练与晋升](TERMINAL_LEARNING.md) · [复现方法](TERMINAL_REPRODUCE.md) · [下载离线复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v56-review.zip)

机械臂在两轮探索中收集了 59 条可用于训练的目标推送。V56 根据 RGB-D 观测，从目标区反推最后一次接触需要的进场空间。起碰分类器参与候选动作排序，每次只执行选定序列的第一推，再根据新观测重算。

108 个新布局中，V56 联合成功 **58/108（53.70%）**，距 55% 目标还差两局，搜索 P95 为 **112.48 毫秒**。V46 成功 63 局。第四推结束时两边各通过 43 局，第五推分别补回 15 和 20 局。独立晋升测试保留了 V46。两组新场景同时改变物体形状与目标摩擦，另有 [16 个固定布局的摩擦交换对照](TERMINAL_TRANSFER.md)。

[低摩擦成功实录](../reference/terminal/low-pair.mp4) · [高摩擦失败实录](../reference/terminal/high-pair.mp4) · [V56 改善案例](../reference/terminal/action-pair.mp4) · [V56 退步案例](../reference/terminal/regression-pair.mp4)

## V50–V52 · 世界模型参与 Franka 闭环规划

**[观看实测对照，逐个查看 108 个布局](https://lhappycureall.github.io/physical-ai-simulation-lab/#results)** · [V52 结果](CONTINUAL_RESULTS.md) · [训练与回滚](CONTINUAL_LEARNING.md) · [自主探索](CONTINUAL_EXPLORE.md) · [长时旋转](CONTINUAL_LONG.md)

V50 采集新探索数据，V51 对四批经验做增量学习，通过一次更新、自动回滚三次。V52 使用冻结的模型修正位置和偏航预测，在物理求解器复核过的候选中选择动作。37 个布局里共改选了 43 次实际推送。

| 108 个新布局 | V46 | V52 |
|---|---:|---:|
| 联合通过 | 48（44.4%） | 46（42.6%） |
| 邻物越界 | 23 | 18 |
| 搜索 P95 | 112.62 毫秒 | 116.41 毫秒 |
| 第四推后已通过 | 36 | 42 |
| 第五推挽回 | 12 | 4 |

搜索耗时达标，联合成功率低于 55% 目标。配对差异的 95% 区间包含零。继续保留 V46 做基线，重点排查最后一推之前的可达性。独立的长时动力学实验中，专用起碰预测器的平均精度 AP 从 0.122 提高到 0.232。这条分支还没有参与机械臂控制。

[下载复核包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v52-review.zip)，执行 `python v52-review.zip` 可核对 248 局评分表。解压后打开 `inspect.html`，逐推比较两个控制器。[完整复现说明](CONTINUAL_REPRODUCE.md)包括原始观测复核和本地 Isaac Sim 运行命令。

## 从七个实验入门

[下载 labs.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/tutorials/labs.zip)，在下载目录运行下面的命令。只需 Python 3.10 或更高版本。预期最后一行是 `PASS  7/7 labs`。

```sh
python labs.zip
```

[英文讲义](../tutorials/README.md)串起了 V1–V48。先学物性辨识、RGB-D 重建和旋转误差，再比较[接触求解器的预条件](../tutorials/04-newton-krylov.md)、检查[隐式梯度](../tutorials/05-adjoint.md)，最后做闭环规划和配对评测。教学模型做了简化。最后一课用已记录的 Isaac Sim 数据，完整复算可用下面的轨迹包。

## V49 · 自主探索与自我学习

[主动探索](SELF_LEARNING.md) · [常规试推对照](ACQUISITION.md) · [阶段目标与验收条件](ROADMAP.md) · [配对数据](../reference/discovery/passive/comparison.json)

在相同的 16 个探索布局上分别采集自主选动作和常规试推数据，另用 12 个新布局测试。共完成 44 局 Isaac Sim 仿真，覆盖 28 个不同布局。Franka 在 32 次可选机会中主动改选 15 次，用 40 次 RGB-D 观测更新模型，随后冻结权重。

独立测试由 V46 执行。在同一批 35 次目标动作上，主动学习模型相对 V46 的平均位置误差从 3.94 降至 3.81 毫米，三维旋转误差从 6.26° 升至 6.36°。两项变化的置信区间都包含零。这轮试验由 V46 负责动作执行。V52 进一步检验了把学习结果用于实际闭环控制的效果。

## 第一次复现

**[下载 1.6 MB 复算包](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip)** · [V48 评分规则](RETURN_PROTOCOL.md) · [V43 权重](../reference/steer/learning/weights.npz) · [V44 配对结果](../reference/steer/scores/pilot.json)

将压缩包下载到本地，在下载目录执行下面的命令。只需要普通 Python，无需克隆仓库或安装 Isaac Sim。

```sh
python franka-starter.zip
```

脚本根据 208 次操作的 240 Hz 物体中心记录和原始规划计时重新评分。预期输出为 V46 通过 46/104，V48 通过 33/104。解压后打开 `inspect.html`，选择低摩擦布局 000，看看目标已经到位时，哪一项约束导致失败。再尝试运行 `python franka-starter.zip --drift-mm 21`，观察放宽 1 毫米后通过数如何变化。

如发现结果不一致，可以在 [GitHub Issues](https://github.com/LHappyCureall/physical-ai-simulation-lab/issues) 提供操作系统、Python 版本、命令、输出和布局编号。

## V47–V48 · 反向可达性与失败轨迹反事实训练

[实验报告](RETURN.md) · [训练集和模型](RETURN_LEARNING.md) · [实际分支复演](RETURN_FORKS.md) · [长时旋转实验](RETURN_LONG.md) · [评测协议](RETURN_PROTOCOL.md)

V47 从旧轨迹中提取实测动作和模型预测的替代分支。V48 从目标区域倒推可行接近方向，用估计摩擦调整推进距离。另在 8 个历史失败布局上用 Franka 复演原动作与替代动作。只有 4 组满足起点一致性要求，其中 2 组出现明确的单步改善。

| 104 个新布局 | V46 | V48 |
|---|---:|---:|
| 联合成功 | 46（44.2%） | 33（31.7%） |
| 第三推后平均欠推量 | 36.67 毫米 | 29.43 毫米 |
| 最终欠推超过 10 毫米 | 36 | 47 |
| 邻物越界 | 17 | 18 |
| 在线规划 P95 | 114.36 毫秒 | 103.36 毫秒 |

**耗时达标，成功率退步。** 第四推后仍需补救且尚未越界的布局中，V46 最终成功 14/50，V48 只成功 2/49。两组剩余布局并不完全相同。建议保留 V46 作为闭环基线，重点检查最后一推的可选接触方向。规划耗时不含视觉采集与动作执行。

[![Franka 高摩擦布局的移障实测与预测对照](../reference/return/high-pair.png)](../reference/return/high-pair.mp4)

[高摩擦移障成功](../reference/return/high-pair.mp4) · [低摩擦到位但越界](../reference/return/low-pair.mp4) · [104 个配对布局回放](../reference/return/inspect.html)

## V45–V46 · 提前绕行，能否给最后一推留出空间？

[完整实验](PASSAGE.md) · [失败轨迹训练](PASSAGE_LEARNING.md) · [长时旋转测试](PASSAGE_LONG.md) · [评测协议](PASSAGE_PROTOCOL.md) · [下载后离线回放](../reference/passage/inspect.html)

用 568 条历史轨迹学习判断哪些操作容易让目标停在终点前。Franka 试推后最多向前搜索四步，可选择提前绕行或主动移开一个邻物。每次只执行第一步，再读取 RGB-D 和手部冲量重新规划。推动目标时，控制器按风险以仿真时间 7.5 或 15 Hz 请求视觉修正。

| 104 个新布局，两版使用相同初始条件 | V38 | V46 |
|---|---:|---:|
| 联合成功 | 48（46.2%） | 47（45.2%） |
| 目标中心到终点不超过 10 毫米 | 62 | 50 |
| 邻物在任一物理步越过 20 毫米限制 | 35 | 18 |
| 沿起点到终点方向欠推超过 10 毫米 | 15 | 26 |
| 规划 P95（不含取图和执行） | 171.83 毫秒 | 136.87 毫秒 |

**耗时达标，联合成功还差 5 个布局。** 低摩擦组从 24/52 升到 27/52，高摩擦组从 24/52 降到 20/52。两版在 39 个布局都通过，各自另有 9 个和 8 个独有成功。配对结果不足以说明成功率提高。

[![Franka 低摩擦实测，左上区域展示仿真画面与预测路线，右侧为相机反馈](../reference/passage/low-pair.png)](../reference/passage/low-pair.mp4)

直接查看两组的第一个布局。[低摩擦绕行成功，误差 2.92 毫米](../reference/passage/low-pair.mp4) · [高摩擦移障后仍失败，误差 31.15 毫米](../reference/passage/high-pair.mp4)

在机械臂连续两个行程都发生物体间碰撞的样本中，下一步目标旋转预测误差从 4.94° 降到 3.72°。另做的 8 个 84 秒无相机重置场景中，反复碰撞后的绝对姿态误差仍有 91.57°。长时漂移仍是主要问题。

## V43–V44 · 下一推之后，还有空间完成任务吗？

[V43 训练](STEER_LEARNING.md) · [模型权重](../reference/steer/learning/weights.npz) · [V44 报告](STEER.md) · [48 条 Franka 轨迹](../reference/steer/pilot/) · [逐布局评分](../reference/steer/scores/pilot.json) · [相机调度](STEER_LONG.md)

V43 用 1,305 个中间状态学习后续成功概率，加入姿态和可用空间后，历史留出集的 Brier 损失从 0.2182 降至 0.1294。V44 在另外 12 个新布局上比较四种控制器，V42 和 V44 各成功 4 次。另有 24 个五物体场景用于相机调度回放。

## V41–V42 · 从失败轨迹学习，机械臂能否把最后一推做准？

[完整实验](REFINE.md) · [困难样本重放](REFINE_LEARNING.md) · [长时旋转与视觉反馈](REFINE_LONG.md) · [评测方法](REFINE_PROTOCOL.md) · [逐布局结果](../reference/refine/scores/)

V41 从之前的 168 条执行轨迹学习位置和偏航修正。V42 先规划接近目标的动作，再搜索不同接触位置和推动方向。推动目标时，机械臂按仿真时间以 15 Hz 采集 RGB-D，根据实际偏移修正推杆轨迹。每次实验含试探动作在内最多推动五次。

| 同一批 104 个新布局 | V38 | V42 |
|---|---:|---:|
| 目标最终误差不超过 10 毫米 | 60 | 39 |
| 邻物在任意时刻越过 20 毫米限制 | 34 | 16 |
| 两项同时通过 | 43（41.3%） | 36（34.6%） |
| 平均横向误差 | 7.82 毫米 | 10.64 毫米 |
| 在线搜索 P95 | 147.11 毫秒 | 143.48 毫秒 |

主评测中规划耗时达到 150 毫秒以内的目标，联合成功率仍低于 50%。计时不含相机采集、视觉处理和机械臂运动。分析 47 次用尽步数且仅因目标没到位而失败的实验，发现其中 42 次在最后一推前就已经预测到够不到目标。更早判断下一步是否还有可行的接触位置，是后续实验的重点。

[![高摩擦布局中，Franka 根据相机观测做末端修正，底部为同布局 V38 和 V42 的目标距离](../reference/refine/high-pair.png)](../reference/refine/high-pair.mp4)

**两段 Isaac Sim 原始评测录像** · [高摩擦组首个布局，最终误差 4.14 毫米](../reference/refine/high-pair.mp4) · [低摩擦组首个布局，最终误差 8.33 毫米](../reference/refine/low-pair.mp4)。两个布局都在最后一推到位，完整评测保留全部失败记录。

## V39–V40 · 让开一条路之后，能把目标推到位吗？

[闭环评测](HORIZON.md) · [成功与失败轨迹学习](HORIZON_LEARNING.md) · [长时旋转预测](HORIZON_LONG.md) · [原始结果](../reference/horizon/scores/)

我们将 42 条成功轨迹和 126 条失败轨迹按布局划分，用真实执行记录和世界模型生成的动作训练价值网络。模拟 Franka 每次推动后用 RGB-D 重新定位三个物体，最多向前搜索四步，联合考虑它们的平移与转动。验收要求目标最终误差不超过 10 毫米，两个邻物在整个过程中的最大位移均不超过 20 毫米。

**108 个新布局中有 38 个通过，联合成功率为 35.2%。** 362 次在线搜索全部用时低于 200 毫秒，第 95 百分位为 109.68 毫秒。计时不含相机处理和机械臂运动。12 个配对布局中，V40 比 V38 少了两次邻物越界，也少了两次联合成功。70 次失败里有 48 次仅因目标没到位。另用 12 个新布局测试预留位移余量的策略，成功数从 8 次降到 6 次，单独列入补充实验。

[![Franka 通过移动邻物让出空间，右侧显示规划和实测位移](../reference/horizon/demo.png)](../reference/horizon/make-room.mp4)

**两段 Isaac Sim 实验录像** · [挪开邻物后到位，误差 4.02 毫米](../reference/horizon/make-room.mp4) · [绕行后横向偏离，误差 13.82 毫米](../reference/horizon/detour.mp4)

## V37–V38 · 先挪障碍物，还是绕过去？

[完整评测](SEQUENCE.md) · [高预算离线搜索](SEQUENCE_OFFLINE.md) · [长时训练与消融](SEQUENCE_LONG.md) · [下载交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/sequence/replay.html)

V37 回看了 V36 的 24 个布局。把最近的邻物固定时，静态采样只在 4 个布局里找得到容纳目标物的空间。允许它转动并在 20 毫米内平移，24 个布局都找到了摆放位置。但在探测后扩大两步动力学搜索，只有 7 个布局找到了预测达标的动作序列。这提示我们要更早决定从哪里接触、先动哪个物体。

V38 在本机 Isaac Sim 中让 Franka 用 RGB-D 重新观察每次推动的结果，再选择下一步。目标中心误差要求不超过 10 毫米，两件邻物在每次推动结束时相对初始位置的偏移都不得超过 20 毫米。探测动作也占用一次机会。

| 独立测试 | 对照 | 完整策略 | 观察 |
|---|---:|---:|---|
| 三次推动，24 个新布局 | V36 为 7/24 | 9/24 | 目标到位均为 11 次，邻物越界由 10 次降到 7 次 |
| 五次推动，另 12 个布局 | 只推目标物为 3/12 | 7/12 | 每个物理时间步都检查时，完整策略为 6/12 |

两组的配对检验均未达到统计显著性。三步主实验中，允许移障和只推目标物都成功了 5/12 次。完整策略的 94 次探测后搜索全部在 200 毫秒内完成，P95 为 119.92 毫秒，最大值为 153.12 毫秒。计时不含相机处理和机械臂执行。

[![Franka 为黄色目标物腾出空间](../reference/sequence/franka.png)](../reference/sequence/make-room.mp4)

[主动移障补录](../reference/sequence/make-room.mp4) · [目标到位但邻物越界](../reference/sequence/detour.mp4) · [五次推动闭环成功](../reference/sequence/five-push.mp4)

第一段视频使用原试验动作重新执行，补录过程单独计量。其余两段来自闭环原始录像。交互回放可以离线查看全部 96 次试验的 424 帧相机观测，并在相同布局之间切换控制器。默认打开低摩擦 004 号布局的第二次推动。

长时训练使用 192 个 72 秒四物体世界，另有 24 个验证世界。用冻结的 V31 和 V33 预测训练循环融合层，同时训练每帧清空记忆的对照模型，各 2,880 步。新增的 8 个八物体世界各测试 84 秒，循环融合的平均位置和旋转误差为 89.95 毫米和 96.57°，固定等权融合为 88.63 毫米和 95.38°。循环模型的优势未能持续到末段，本轮在线控制沿用冻结的接触和姿态修正模型。

## V35–V36 · 接触可达性、多阶段规划与离线强化学习

[完整报告与复现](REACH.md) · [接触可达性分析](../reach_lab/contact.py) · [在线规划器](../reach_lab/planner.py) · [强化学习训练](../reach_lab/learn.py) · [常规场景视频](../reference/reach/franka.mp4) · [侧推视频](../reference/reach/lateral.mp4) · [下载交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/reach/replay.html)

**任务要求在三次推动内让目标物离指定位置不超过 10 毫米，同时每次推完后，两件邻物各自离初始位置都不超过 20 毫米。** V35 从 RGB-D 扫描轮廓判断推杆能否落下、会先接触哪个物体，再预测第一推后能否从新的方向继续接近。V36 加入动作价值网络与邻物越界风险预测。Franka 每次只执行当前计划的第一推，重新观察后再规划。

[![Franka 接触规划与联合达标情况](../reference/reach/franka.png)](REACH.md#primary-comparison)

| 配对实验 | V34 | V35 可达性规划 | V36 仅加动作价值 | V36 完整策略 |
|---|---:|---:|---:|---:|
| 主实验 | 0/12 | 2/12 | 0/12 | 0/12 |
| 独立复测 | 1/12 | 未测 | 未测 | 3/12 |
| 旋转 52° 的新布局 | 0/12 | 2/12 | 未测 | 2/12 |

合并前两批常规布局，V36 完整策略比 V34 多成功两次。配对检验的 p 值为 0.50，尚不能确认稳定提升。V36 的 21 次失败中，有 16 次没有在最后复核的候选中找到预测达标的动作。旋转场景单独统计，V36 实际执行 13 次侧推和 2 次反向推，目标平均误差由 101.29 毫米降到 12.53 毫米，但邻物仍有 8 次越界。[逐布局结果](../reference/reach/scores/summary.json)

**三批共完成 108 次闭环执行，214 次试推后的实际搜索全部在 200 毫秒内完成。** 中位耗时 56.01 毫秒，P95 为 83.76 毫秒，最慢 100.95 毫秒。计时包括候选生成、物理复核、网络推断和排序，另计预热、图像处理和机械臂执行。交互回放下载后可离线打开，逐帧对照指令、预测落点、实际位置和越界风险。

世界模型残差网络与消融组各训练 2,400 步，离线强化学习与执行记录对照组各训练 6,400 步。旧数据按布局分组，只有 64 个训练回合进入拟合。另有 10,752 条模型生成的决策样本和 832 条重新指定目标的终局样本。留出集上的终局价值预测误差减小，但越界概率的校准变差。新增训练覆盖试推后的两步动作，长期自由滚动仍参考 V33 的 84 秒评测。[训练与消融结果](REACH.md#v36-offline-reinforcement-learning)

## V33–V34 · 多保真世界模型与 Franka 在线 MPC

[完整实验与复现](FIDELITY.md) · [训练代码](../fidelity_lab/train.py) · [规划器](../fidelity_lab/planner.py) · [六自由度求解器](../fidelity_lab/contact.cpp) · [Franka 视频](../reference/fidelity/franka.mp4) · [评分文件](../reference/fidelity/scores/) · [下载 RGB-D 回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/fidelity/replay.html)

**三批实验共完成 96 次 Isaac Sim 闭环执行，试推后的 192 次规划全部在 200 毫秒内完成，最慢 94.28 毫秒。** 主实验中，GPU 并行评估 32 条动作序列，CPU 对其中 6 条做六自由度隐式接触复核。完整策略的规划中位耗时为 33.44 毫秒，P95 为 47.48 毫秒。计时包括 GPU 同步、复核和排序，模型加载、预热、相机处理与动作执行另计。

[![Franka 推物过程、目标误差与规划耗时](../reference/fidelity/franka.png)](FIDELITY.md#paired-closed-loop-test)

对同样的 24 次推行动作，邻物最大位移的平均绝对预测误差从 8.19 毫米降到 2.54 毫米，加入在线纠偏后为 2.37 毫米。主实验四种策略均只有 1/12 的布局同时满足目标误差不超过 10 毫米、每次推完邻物离初始位置不超过 20 毫米。完整策略有 10 个布局在最后一推时找不到预测达标的候选。两批新布局分别测试扩大复核范围和调整推杆终点，均未提高联合成功率。[逐布局失败分析](../reference/fidelity/scores/diagnosis.json)

**V33 将梯度回传窗口延长到 400 毫秒。** 两组各训练 1,440 步。八物体 84 秒开环首测的旋转误差由 V31 的 105.09° 降至 103.51°，复测从 97.96° 升至 101.24°。独立五物体视觉实验中，5 Hz RGB-D 反馈与在线修正将平均误差控制在 1.33 毫米和 1.46°。这些结果依赖持续观测，长时开环姿态漂移仍待解决。[训练消融和长时曲线](../reference/fidelity/dynamics.png)

## V31–V32 · 碰撞事件训练与 GPU 并行多重射击

[完整实验报告与复现](SHOOTING.md) · [旋转残差训练](../shooting_lab/train.py) · [并行轨迹优化](../shooting_lab/shoot.py) · [Franka 视频](../reference/shooting/franka.mp4) · [评分文件](../reference/shooting/scores/) · [下载 RGB-D 回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/shooting/replay.html)

**V32 两批独立实验共完成 96 次 Franka 闭环执行。** 完整策略的 48 次试推后搜索都在 200 毫秒内完成。主实验的中位耗时为 9.57 毫秒，P95 为 14.84 毫秒。计时包含物性更新、候选生成、轨迹优化、GPU 同步和风险排序，另计相机处理与机械臂执行耗时。

| 主实验策略 | 搜索中位数 | 平均落点误差 | 邻物越界 | 同时达标 |
|---|---:|---:|---:|---:|
| V30 联合规划复测 | 466.20 毫秒 | 23.47 毫米 | 6/12 | 2/12 |
| V32 冷启动 | 10.43 毫秒 | 13.85 毫米 | 10/12 | 1/12 |
| 加在线热启动 | 9.28 毫秒 | 19.24 毫米 | 10/12 | 0/12 |
| 再加伴随梯度预条件 | 10.36 毫秒 | 11.97 毫米 | 10/12 | 1/12 |
| 再加不确定性惩罚 | 9.57 毫秒 | 16.56 毫米 | 10/12 | 1/12 |

达标要求目标误差不超过 10 毫米，且每次推送结束时两个邻物相对初始位置的位移都不超过 20 毫米。在线加速依赖独立训练的平面推物模型。同一批已执行动作中，轻量模型对邻物最大位移的预测误差为 14.29 毫米，V31 六自由度模型为 4.05 毫米。追加实验加强邻物惩罚后，越界从 8/12 降到 4/12，平均落点误差却从 13.83 毫米升到 29.62 毫米。

[![V32 实际推送、邻物位移与搜索耗时](../reference/shooting/franka.png)](SHOOTING.md#primary-closed-loop-experiment)

**V31 增加碰撞事件加权、旋转动力学残差和多假设误差校准。** 在两组各 16 个八物体场景的 84 秒开环测试中，启用旋转残差后，平均角误差分别减少 6.63° 和 0.52°。第二组统计区间跨过零。独立视觉实验中，5 Hz RGB-D 反馈将第二次碰撞后一秒内的平均角误差从 72.78° 降至 1.55°。标称 90% 的角误差范围覆盖了 89.5% 的观测样本。

## V29–V30 · GPU 并行规划与可微轨迹优化

[完整报告与复现](ADJOINT.md) · [多时间尺度训练](../adjoint_lab/train.py) · [CUDA 伴随梯度](../adjoint_lab/gpu.py) · [在线 MPC](../adjoint_lab/planner.py) · [Franka 视频](../reference/adjoint/franka.mp4) · [原始评分](../reference/adjoint/scores/) · [下载 RGB-D 回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/adjoint/replay.html)

**V30 在 Isaac Sim 中完成了 12 个布局、4 种策略、48 次 Franka 闭环实验。** 机械臂先试推，再用 RGB-D 位姿和手端冲量更新质量与摩擦估计。GPU 同时模拟最多 20 个候选动作和 5 组物性假设。联合规划要求目标误差不超过 10 毫米，每次推送结束时两个邻物的位移都不超过 20 毫米。

| 策略 | 搜索中位耗时 | 平均落点误差 | 邻物越界 | 同时达标 |
|---|---:|---:|---:|---:|
| CPU 联合规划 | 4.70 秒 | 18.84 毫米 | 8/12 | 2/12 |
| GPU 仅优化目标 | 0.72 秒 | 9.84 毫米 | 10/12 | 2/12 |
| GPU 联合规划 | 0.79 秒 | 17.58 毫米 | 6/12 | 3/12 |
| GPU 联合规划加伴随优化 | 2.48 秒 | 19.58 毫米 | 8/12 | 3/12 |

GPU 联合规划有 17/24 次搜索在 1 秒内完成，尚不能保证每次都按时返回。伴随优化通过隐式接触方程反传梯度，再用原始目标函数复算候选轨迹。23 次搜索中有 21 次预测代价下降，实际达标数持平。推送结果的不确定性仍被低估。

[![Franka 推送、预测轮廓和 48 次闭环执行结果](../reference/adjoint/franka.png)](ADJOINT.md#franka-results)

**V29 通过 1、3、6、12 步的运动变化训练世界模型。** 加入角冲量一致性和能量耗散惩罚后，96 个碰撞窗口的每步能量收支误差从 28.39 降到 25.47 毫焦，累计角冲量误差没有改善。两批独立的 84 秒八物体场景中，V27 与 V29 等权融合相对 V27 分别减少 11.33 和 10.67 毫米的位置误差，旋转误差仍超过 100°。另在 8 个五物体场景里，5 Hz RGB-D 反馈将第二次碰撞后 1 秒内的平均角误差从开环的 59.00° 降到 3.02°。

## V27–V28 · 用隐式多点接触模型为 Franka 在线规划

[完整报告与复现](COUPLED.md) · [分块预条件求解器](../coupled_lab/solver.py) · [联合规划](../coupled_lab/planner.py) · [八份评分](../reference/coupled/scores/) · [Franka 视频](../reference/coupled/franka.mp4) · [下载 RGB-D 交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/coupled/replay.html)

**V28 将隐式接触计算直接用于下一次推送的动作选择。** 在本机 Isaac Sim 中，Franka 先试推，再根据 RGB-D 位姿和手端冲量更新目标物的质量与摩擦估计。两个新控制器都用 V27 模拟候选动作。目标物、两个邻物、桌面和移动推杆的接触冲量在同一个系统里求解。每次执行第一条动作后重新观测和规划。

[![Franka 推送、预测轮廓和 48 次闭环执行对比](../reference/coupled/franka.png)](COUPLED.md#franka-closed-loop)

联合规划为每个邻物选择向外移动 0、10 或 18 mm 的期望位置，综合目标误差、邻物偏差、几何间隙和最差 20% 情况下的位移风险。20 mm 预算允许付出代价后超出，24 次试推后决策中有 16 次使用了松弛量。

| 12 个相同布局上的控制策略 | 目标误差 | 邻物峰值位移均值 | 提前停止 | 越过 20 mm | 两项目标同时达成 |
|---|---:|---:|---:|---:|---:|
| V26 风险规划 | 12.01 mm | 38.94 mm | 0 | 9 | 2 |
| V26 几何保护 | 78.84 mm | 1.30 mm | 11 | 0 | 0 |
| V28 仅优化目标落点 | 6.04 mm | 45.47 mm | 0 | 11 | 1 |
| V28 联合规划 | 18.08 mm | 31.98 mm | 0 | 9 | 2 |

两项目标要求落点误差不超过 10 mm，且每次推送结束时邻物位移均不超过 20 mm。另以 240 Hz 统计整条轨迹的峰值。联合规划完成了所有推送，试推后规划耗时中位数为 6.84 秒。相比 V26 风险规划，联合成功数持平，邻物平均峰值位移更小，目标误差更大。

### V27 分块 Newton–Krylov 与长时递推

每个刚体用一个 6×6 对角块保留平移和旋转的耦合，批量 Cholesky 分解后用于预条件共轭梯度法。每次物理积分步长为 1/60 秒，按每个世界的非线性残差决定 Newton 和 CG 的有效迭代次数。反向使用隐式伴随法，接触切换和未收敛的步仍存在梯度近似。

两组训练使用同一随机种子、192 条四物体 72 秒轨迹，每组完成 2,880 次更新。实验组把姿态损失系数从 1 提高到 2，角速度损失系数从 0.004 提高到 0.012。两组验证集都选中第 288 步。状态连续传递 72 秒，梯度每 0.1 秒截断。

[![数值残差、200 毫秒碰撞预测、84 秒开环和 RGB-D 反馈](../reference/coupled/summary.png)](COUPLED.md#ablations)

* 96 个相同碰撞初态中，相对残差超过 1% 的次数依次为标量预条件 45 次、固定分块 30 次、自适应分块 7 次。200 毫秒窗口末端角误差从 V25 的 18.83° 降至 V27 的 18.34°。
* 首批 16 个八物体场景中，84 秒平均角误差从 V25 的 95.51° 升至 V27 的 105.09°。三种预测取平均能改善位置，但深度超过 5 mm 的重叠比例升至 3.69%。
* 补充 16 个全新八物体场景后，V25 与 V27 的平均角误差分别为 100.20° 和 97.07°。等权融合两者再修正位置重叠后为 96.80°。两个批次中的相对表现反转，长时旋转误差尚未稳定改善。
* 在八个五物体视觉场景中，V28 以 5 Hz 接受 907/952 次更新，平均误差为 2.17 mm、2.46°。第二次碰撞后的一秒内角误差为 2.18°，高于 V27 直接更新的 1.98° 和 V25 的 1.67°。

## V25–V26 · 隐式接触、长时预测不确定性与风险约束控制

[完整实验与复现命令](IMPLICIT.md) · [隐式求解器](../implicit_lab/solver.py) · [接触动力学](../implicit_lab/engine.py) · [风险约束 MPC](../implicit_lab/planner.py) · [八份评分](../reference/implicit/scores/) · [下载离线交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/implicit/replay.html)

**短时碰撞预测更准，连续碰撞后的长时旋转漂移仍然明显。** 在 48 个五物体场景中，从前两次碰撞各自发生前两个物理时刻开始预测，共得到 96 个窗口。从初始化算起 200 毫秒后，V25 的位置误差从 V23 的 15.38 mm 降至 10.17 mm，角误差从 23.48° 降至 19.16°。两版训练数据和模型也有变化。

[![短时接触、长期开环、视觉更新和区间覆盖率](../reference/implicit/summary.png)](IMPLICIT.md)

### V25 如何联合训练接触求解器和神经网络

本机 Isaac Sim 以 120 Hz 采集物理轨迹。每个世界建立一个 6N 阶接触系统，GPU 批量求解多个世界。前向采用半光滑 Newton 法和 Jacobi 预条件共轭梯度法，反向在近似驻点上求解伴随方程。网络学习摩擦、恢复、柔顺性和切向滑移修正。固定接触分支下的有限差分检验已通过，接触切换和迭代残差仍会影响梯度。

在 96 个相同初始系统上，Jacobi 预条件把未达到 1% 相对残差目标的数量从 23 个降到 18 个。自适应策略根据平移、转动和外力把部分 60 Hz 区间细分成两个 120 Hz 步。1,152 个区间中细分了 747 个，累计接受 1,899 步，其中 398 步未达到该残差目标。批量运行仍会计算掩码分支，步数节省不能直接换算为 GPU 提速。

RTX 4090 上训练三个随机种子，每组 2,400 次更新。192 条四物体训练序列各连续推进 60 秒，每 0.1 秒截断梯度。24 条验证序列用于选择权重，20 条六物体序列用于校准不确定性。测试使用新轨迹，沿用前期留出的异形物体。六物体校准集与测试集共享部分形状。

| 独立评测 | 对照 | 新方法 |
|---|---:|---:|
| 五物体 18 秒平均角误差 | V24 融合 80.21° | 三模型融合 76.40° |
| 八物体 72 秒平均位置误差 | V24 融合 102.33 mm | 三模型融合 97.09 mm |
| 八物体 72 秒平均角误差 | V24 融合 100.70° | 三模型融合 98.84° |
| 八物体第二次碰撞后 1 秒 | V24 融合 74.63° | 三模型融合 68.37° |
| 五物体 5 Hz RGB-D 第二次碰撞后 1 秒 | V24 反馈 5.96° | V25 直接更新 4.17° |

三模型先平均位置、融合四元数，再沿用 V24 的 24 秒时间权重与 V21 融合。八物体全程平均角误差改善 1.86°，配对 95% 区间为 0.36° 至 3.39°。第二次碰撞后改善 6.26°，区间为 −2.51° 至 14.90°。第十二次碰撞后只改善 0.09°。关闭接触网络的自适应组全程角误差为 97.31°，优于融合组。单模型自适应步长在两组长时测试中都落后于固定步长。

### V26 的视觉、风险与闭环退步

不确定性实验按每个场景每 6 秒的平均误差校准单侧上界。三模型分歧给出的 90% 名义角误差上界在五物体上的实际覆盖率为 81.25%，在八物体上为 96.88%，对应平均上界为 110.50° 和 134.93°。物体数变化后无法保证覆盖率。八个视觉场景共接受 686/712 次 RGB-D 更新，5 Hz 直接更新的全程误差为 1.67 mm、2.79°，优于按历史偏差加权融合的 2.01 mm、3.36°。

机械臂另用冻结的 V21 图模型预测推送结果。每次试推后根据 RGB-D 位姿和手端冲量更新 49 个质量与摩擦假设，按概率最差的 20% 计算邻物位移 CVaR，上限设为 20 mm。V25 隐式核用于自由物体和视觉预测。长时误差上界与机械臂的材料风险分别估计。

* [首轮 48 次执行](../reference/implicit/scores/robot.json)中，风险 MPC 相比期望代价控制把邻物最大端点位移均值从 47.05 mm 降到 43.10 mm，落点误差却从 8.63 mm 增至 13.52 mm，12 个布局全部越界。[查看仿真视频](../reference/implicit/franka.mp4)。
* [后续 36 次执行](../reference/implicit/scores/guard.json)换用 12 个布局。加入几何检查后，12 次缩短推程，9 次提前停止。越界降为 0/12，但平均落点误差升至 81.23 mm，目标达成也是 0/12。[查看保护策略视频](../reference/implicit/guard.mp4)。
* [事后几何检查](../reference/implicit/scores/geometry.json)在每个布局采样 4,500 种终点姿态。邻物固定时，第二轮没有布局找到无重叠的候选。把近邻假设向外平移 10 mm 后，有 7 个布局出现候选。下一步值得测试的是在位移预算内协同规划目标物和邻物的运动。静态采样无法证明动作可达。

## V23–V24 · 把接触求解后的状态传给下一步

[完整实验报告](RECURSIVE.md) · [多点接触几何](../recursive_lab/manifold.py) · [可微物理引擎](../recursive_lab/engine.py) · [联合训练代码](../recursive_lab/train.py) · [权重](../reference/recursive/model/) · [八份评分](../reference/recursive/scores/) · [Franka 视频](../reference/recursive/franka.mp4) · [下载离线交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/recursive/replay.html)

**多点接触有助于预测碰撞后的短时运动，纯递推在 60 秒开环上仍落后于 V21。** 随后在独立的 20 个八物体场景中，用验证集确定的时间权重融合 V21 与 V23，平均角误差从 91.04° 降到 88.63°。完整几何修正后，平均位置误差从 96.18 mm 降到 89.41 mm。最后六秒的角误差仍有 102.87°。

### V23 如何传递物理状态

在本机 Isaac Sim 中用 120 Hz CPU PhysX 采集轨迹。递推引擎每秒推进 60 步，每步接收上一步的质心、姿态、线速度和世界坐标系下的角动量。通过组合刚体的旋转惯量恢复角速度，计算各个接触点的相对速度。施加成对冲量及其力矩后，以中点法更新三维朝向。

桌面接触用最多四个实际顶点。物体间从最近的四对拼块中筛选接触，对每对有向盒检查 15 个分离轴。每步执行四轮投影 Jacobi 迭代。一个 2,516 参数的网络学习修正摩擦、恢复系数以及法向和切向迭代步长，梯度穿过展开的接触求解。V21 的 Newton–Krylov 读出保留为对照。候选接触数量有限，离散切换处的导数和接触互补条件均有近似。

在 RTX 4090 上使用 240 条四物体 48 秒训练轨迹，完整组与对照组各训练 5,760 步。每次更新包括 40 条持续递推的序列和 96 个短片段。完整组每 0.1 秒截断梯度，状态连续传递 48 秒。对照组每 0.1 秒用真值重置状态。两组均由验证集选中第 3,456 步，独立测试都从初始状态连续开环。训练只用一个随机种子，测试使用新随机种子，异形物体沿用前期留出的形状族。

[![短时碰撞、八物体长时开环和五物体视觉反馈的三组独立实验](../reference/recursive/dynamics.png)](RECURSIVE.md)

### 连续碰撞与开环预测

在 [95 个局部窗口](../reference/recursive/scores/local.json) 中，用碰撞前两个仿真时刻的实测状态初始化一次，再递推 0.2 秒。单点接触、多点接触、多点加神经残差的平均角误差分别为 **35.12°、26.35°、22.25°**。这项诊断和从场景开始一直递推的评测要分开看。

| 从场景开始开环预测 | 五物体 18 秒角误差 | 五物体第二次碰撞后 | 八物体 60 秒角误差 | 八物体第二次碰撞后 |
| --- | ---: | ---: | ---: | ---: |
| V21 | 83.13° | 76.22° | 96.64° | 83.21° |
| 单点接触 | 113.50° | 100.76° | 117.73° | 104.40° |
| 多点接触 | 91.87° | 78.05° | 107.84° | 94.67° |
| 训练时每段重置 | 80.23° | 66.11° | 97.65° | 77.13° |
| 推理时每步清零角动量 | 96.45° | 92.42° | 104.87° | 94.24° |
| V23 完整递推 | 85.28° | 67.99° | 103.77° | 82.77° |

在 47 个满足条件的五物体场景中，第二次碰撞后一秒的平均角误差相对 V21 改善了 8.22°，配对抽样的 95% 区间为 1.54° 至 14.86°。在 16 个八物体场景中，60 秒平均角误差却增加 7.13°，位置误差也从 108.43 mm 上升到 123.05 mm。重置训练组的整段平均角误差更低，持续递推训练的收益尚未得到验证。

### 额外复核与几何代价

看到主测试结果后，又采集了两批独立场景。[16 个六物体场景](../reference/recursive/scores/settling.json) 表明，增加低速静止判断可以把位置误差从 101.23 mm 降到 94.42 mm，角误差却从 101.93° 上升到 103.70°。

另一项实验让两套模型独立预测，V23 的权重随时间指数衰减，位置线性混合，旋转沿 SO(3) 最短弧插值。用 24 个验证场景选出的时间常数均为 24 秒。以下为[另外 20 个八物体场景](../reference/recursive/scores/blend.json)的 60 秒结果。

| 方法 | 平均位置误差 | 平均角误差 | 第二次碰撞后角误差 |
| --- | ---: | ---: | ---: |
| V21 | 96.18 mm | 91.04° | 74.61° |
| V23 | 114.29 mm | 97.07° | 74.79° |
| 融合预测 | 87.97 mm | 88.63° | 69.16° |
| 融合后加几何修正 | 89.41 mm | 88.63° | 69.16° |

相对 V21，融合预测在 16 个场景改善角度，平均改善 2.41°，95% 区间为 0.46° 至 4.19°。直接插值时有 33.39% 的物体帧穿过桌面超过 5 mm。发现这一问题后，额外使用原有的边界投影与拼块分离算法，将该比例降至零。在 336,000 个物体对样本中，超过 5 mm 的深度重叠从 13,175 次降至 93 次。这是逐帧的事后位置修正，没有回写动力学状态。

### V24 的 RGB-D 反馈与 Franka

在八个五物体场景上，用独立扫描、已标定相机和颜色区分物体。先评分再使用当前观测，712 次更新中有 705 次成功。第二次碰撞后的一秒内，纯开环的角误差为 75.76°，原 V22 的 5 Hz 反馈为 3.05°，V24 为 **2.83°**，位置误差从 V22 的 4.49 mm 降到 **2.48 mm**。交互回放可以切换同一世界、同一时刻的预测方法。

[![四种控制器在相同布局上的 48 次 Franka 仿真](../reference/recursive/franka.png)](../reference/recursive/scores/robot.json)

在独立的 288 次推板测试中，V23 预测目标终点的角误差为 14.59°，高于 V21 的 10.38°。在 240 Hz 关节驱动的 Franka 场景中，各策略先做共同试探，再用相机和手部冲量更新 49 个物性假设，递推模型对最多四个候选推送动作重新排序。

| 控制器 | 平均终点误差 | 10 mm 以内 | 改变首选动作 |
| --- | ---: | ---: | ---: |
| V22 | 9.64 mm | 6/12 | — |
| 单点接触 | 9.48 mm | 6/12 | 6/24 |
| 多点接触 | 9.95 mm | 6/12 | 8/24 |
| 多点加神经残差 | 10.98 mm | 5/12 | 7/24 |

在残差控制器实际执行的 24 次试探后动作上，递推模型的单推预测位置误差为 7.36 mm，V22 对同一批动作预测为 9.09 mm。但残差策略有 9 个布局的终点误差更大。[H03](../reference/recursive/robot/high/residual-003.json) 最后一推改选了第二个候选，终点误差从 V22 的 6.47 mm 增至 14.73 mm。因此仍保留 V22 作为闭环参考控制器。

## V21–V22 · 接触求解更精确，能抑制连续碰撞后的旋转漂移吗？

[完整报告与复现命令](SPATIAL.md) · [六自由度求解器](../spatial_lab/contact.py) · [联合训练](../spatial_lab/train.py) · [模型权重](../reference/spatial/model/) · [八份评分](../reference/spatial/scores/) · [Franka 视频](../reference/spatial/franka.mp4) · [下载交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/spatial/replay.html)

**结论是，增加迭代次数能显著减小接触残差，长时开环的旋转误差仍会累积。** 用同一组权重预测 20 个八物体场景，将 Newton 迭代从 2 步加到 8 步，平均残差降低约 45 倍，48 秒平均角误差却从 95.79° 变为 95.84°。在另一组五物体实验中，定期用相机更新位置和姿态，第二次碰撞后的平均角误差降到了 2.94°。

### V21 的六自由度接触与训练

在本机 Isaac Sim 中用 120 Hz CPU PhysX 采集轨迹。两组模型从 V19 权重开始，在 RTX 4090 上各训练 10,000 步，使用 384 条新的四物体 36 秒轨迹与 9,216 组推板样本。完整模型和关闭冲量的对照组分别由验证集选中第 1,500 和第 500 步。独立测试使用新随机种子，形状沿用前期留出的异形积木。

图神经网络与 GRU 预测每个 100 毫秒区间结束前 25 毫秒的位姿、线速度和角速度。接触层按平行轴定理计算组合刚体的惯量张量，通过接触点力臂和冲量更新角动量。半光滑 Newton 法处理法向互补条件与库仑摩擦，内层用矩阵无关的共轭梯度法求解阻尼正规方程。训练通过展开的求解步骤反向传播。求解后的状态用于当前输出，尚未回写到下一时刻的 GRU 隐状态。

在 381 个实测仿真接触状态上，默认两步 Newton 使用接触有效质量缩放后，平均残差由固定缩放的 0.01015 降到 0.00440 N·s。仍有 346 个状态超过 0.0001 N·s。另测 32 步时只剩 1 个。每个物体用单个桌面支撑点，物体间用半径 19 mm 的球近似接触。按原始几何每秒检查一次，八物体测试仍有 2.82% 的物体对样本穿透超过 5 mm。

[![接触残差、开环旋转误差与视觉更新频率](../reference/spatial/dynamics.png)](SPATIAL.md)

| 八物体 48 秒开环 | 平均位置误差 | 平均旋转误差 | 第二次碰撞后角误差 |
| --- | ---: | ---: | ---: |
| V19 位置修正 | 109.24 mm | 96.03° | 86.64° |
| 相同预算，关闭冲量续训 | 107.08 mm | 96.03° | 87.23° |
| 推理时关闭角冲量耦合 | 107.78 mm | 96.41° | 87.54° |
| 推理时关闭摩擦 | 107.19 mm | 95.47° | 86.22° |
| V21 完整模型 | 107.31 mm | 95.79° | 86.54° |
| 仅从探测估计物性，再用同一 PhysX 引擎回放 | 72.75 mm | 82.96° | 63.22° |

V21 相对 V19 的平均角误差改善为 0.24°，按场景配对抽样的 95% 区间为 −1.32° 至 2.03°。第一次、第二次、第四次、第八次、第十二次碰撞后的一秒里，V21 的平均角误差依次为 56.02°、86.54°、92.88°、98.44°、100.94°。关闭摩擦的结果略好。额外的 PhysX 回放使用原引擎和精确几何，质量平均绝对误差为 4.40 g，摩擦系数误差为 0.0152，最后六秒的姿态误差仍达到 98.17°。

### V22 的 RGB-D 反馈与 Franka 闭环

在八个五物体场景上连续渲染 18 秒，先评分再接收当前观测。712 次更新中通过了 691 次。用物体颜色、一次独立扫描和标定相机估计位姿，再用角动量中点积分、落地制动与静止检测约束短时预测。下载上方 HTML 后可离线切换场景和模型，定位第二次碰撞。

| 第二次碰撞后的一秒 | 平均位置误差 | 平均旋转误差 |
| --- | ---: | ---: |
| V21 开环 | 67.33 mm | 79.49° |
| 1 Hz 视觉反馈及旋转修正 | 11.20 mm | 8.17° |
| 5 Hz 仅用观测重启预测 | 5.58 mm | 3.64° |
| V19 原有 5 Hz 反馈 | 5.59 mm | 2.92° |
| V22 完整 5 Hz 反馈 | 4.18 mm | 2.94° |

V22 在这个窗口内的位置误差更低，角误差比 V19 高 0.02°。视觉反馈只说明两次观测之间的短时预测能力。独立的 384 组推板试验中，目标物终点角误差从 10.30° 降至 10.24°，位置误差保持在约 6.90 mm。

[![Franka 在 12 个布局上的四种策略、逐次预测与实际终点](../reference/spatial/franka.png)](../reference/spatial/scores/robot.json)

Franka 在同一组 12 个布局上分别执行四种策略，每次最多三推。机械臂先从 108 个动作中选择试探动作，再用 RGB-D 和手部冲量更新 49 个质量与摩擦假设。V20 的平均终点误差为 11.21 mm，V21 推理时关闭冲量为 8.63 mm，完整求解为 10.65 mm，增加转角代价后为 8.93 mm。最后一种策略有 9 个布局优于 V20，平均改善的 95% 区间为 −1.99 至 6.24 mm，仍包含零。

值得复查两个例子。[L03](../reference/spatial/robot/low/spatial-003.json) 的最后一推预计旋转 0.60°，实际旋转 22.72°，最终偏离目标 30.12 mm。[H05](../reference/spatial/robot/high/orient-005.json) 的朝向预测误差只有 1.46°，终点仍偏离 18.97 mm。后续应优先验证多点接触几何和求解后状态的递推效果。

## V19–V20 · 物理约束能让世界模型预测得更准吗？

[完整报告与复现命令](CONSTRAINED.md) · [接触求解器](../constrained_lab/contact.py) · [训练权重](../reference/constrained/model/) · [原始评分](../reference/constrained/scores/) · [机械臂视频](../reference/constrained/franka.mp4) · [下载交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/constrained/replay.html)

V19 在同一份 V18 权重上分别进行两次 12,000 步续训。两组使用相同的随机种子、384 条新的四物体 24 秒轨迹和 9,216 组旧推板样本。一组将接触求解纳入反向传播，另一组关闭求解作为对照。两组都由验证集选中第 3,600 步。测试使用新的随机种子，形状仍来自上一阶段留出的异形刚体集合。

### 从 Newton–Krylov 到可微接触

网络输出三种可能的 SE(3) 运动、接触刚度系数与平面预测误差。每个预测时刻固定当前朝向，对物体中心做质量加权的位置修正。两步半光滑 Newton 迭代更新活动接触集，每步使用三次 Jacobi 预条件共轭梯度迭代。训练时在单张 RTX 4090 上批处理多个场景、时刻和假设，通过展开的求解过程反向传播。Isaac Sim 的 PhysX 单独生成训练目标并执行机器人动作。

从五物体测试前 16 个场景抽取 162 个存在物体间活动接触且右端项足够大的线性系统。对同一批系统，预条件使条件数中位数从 25.29 降到 12.28，三步迭代相对残差中位数从 **0.0640 降到 0.0335**。127 个系统残差下降，轨迹误差变化很小。求解器在固定朝向下修正位置，尚未联合求解角冲量与库仑摩擦。

[![固定迭代预算的残差与逐帧穿透复核](../reference/constrained/numerics.png)](../reference/constrained/scores/numerics.json)

| 开环三维质心平均误差 | 五物体，12 秒 | 八物体，36 秒 |
| --- | ---: | ---: |
| 原 V18 权重 | 75.72 mm | 95.87 mm |
| 同预算续训，关闭接触 | 76.01 mm | 90.51 mm |
| 对照模型仅在推理时加入求解 | 79.37 mm | 94.38 mm |
| V19 联合训练并启用求解 | 80.12 mm | 95.38 mm |

八物体测试中，超过 5 mm 的桌面穿透比例由 V18 的 96.15% 降到 0%，主要依靠末端的定向支撑投影。物体间接触在训练时用半径 19 mm 的球体近似，会漏掉异形边缘。追加的独立几何后处理逐块检查碰撞，按估计质量分配水平位移。

| 每秒检查 10 帧 | 超过 5 mm 的重叠，修正前 → 修正后 | 位置误差增量 |
| --- | ---: | ---: |
| 五物体，72 场景 | 2,530 → 0 次 | +0.24 mm |
| 八物体，24 场景 | 7,622 → 4 次 | +0.17 mm |
| 后续独立六物体，32 场景 | 2,452 → 0 次 | +0.18 mm |

每一帧中每对物体最多记一次。几何后处理独立于原始成绩和机械臂策略。八物体的残余重叠最大 6.65 mm。[逐帧结果](../reference/constrained/scores/repair.json)

### 连续碰撞后的旋转误差

前八个五物体测试场景使用 RGB-D 相机。第二次碰撞窗口中，V19 开环角误差为 76.58°，5 Hz 视觉更新后为 5.06°，再加入角速度、接触置信度和支撑判断后为 **4.28°**。同期 V18 惯性反馈为 4.19°。新方法将这个窗口的位置误差从 7.07 mm 降到 6.11 mm，但角度没有超过原方法。八物体 36 秒开环平均角误差仍为 90.80°。交互回放可切换八个相机场景，检查同一时刻的预测与仿真姿态。

### V20 · 自主探测、在线物理属性辨识和闭环规划

Franka 使用相机观测和每次推送的手部累计冲量，在 49 个质量与摩擦组合上更新权重。主动策略比较 108 个短推候选，兼顾潜在观测差异、目标进度和预测误差。规划时按三条预测分支的代价选动作。保留策略还会将已有的第三推计划与最新规划比较。第一推计入三推预算。

| 策略 | 最终平均误差 | 10 mm 内到位 | 第一次 → 第二次质量误差 | 摩擦系数误差 |
| --- | ---: | ---: | ---: | ---: |
| V18 风险策略 | 9.67 mm | 7/12 | 39.5 → 39.5 g | 0.113 → 0.113 |
| V20 固定探测 | 8.74 mm | 8/12 | 39.9 → 41.1 g | 0.128 → 0.123 |
| V20 主动探测 | 7.77 mm | 9/12 | 42.4 → 44.1 g | 0.113 → 0.109 |
| V20 主动探测并检查原计划 | 7.62 mm | 9/12 | 42.6 → 44.4 g | 0.114 → 0.110 |

两组各六个新布局，目标摩擦系数为 0.137 和 0.507，质量在 127–323 g 之间。四种策略共执行 48 次、144 推。保留策略在 5 个布局沿用了原计划，与 V18 相比平均改善 2.05 mm，配对自助法 95% 区间为 −0.19 到 +4.50 mm。与直接主动探测相比，H05 仍退步了 6.02 mm。第二次观测使摩擦估计略有改善，质量估计却变差。现有数据还无法证明保留策略具有稳定优势。

[![低摩擦与高摩擦两组 Franka 仿真结果](../reference/constrained/franka.png)](../reference/constrained/scores/robot.json)

在仓库根目录运行 `python -m constrained_lab.audit reference/constrained` 可核对权重选择、接触残差、视觉更新、全部机器人决策以及后续几何实验。

## V17–V18 · 物体有多重，试推一次就够了吗？

[完整报告与复现命令](OBJECT.md) · [评测规则](OBJECT_PROTOCOL.md) · [Franka 视频](../reference/objects/franka.mp4) · [下载五物体交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/objects/replay.html) · [模型权重](../reference/objects/model/) · [逐场评分](../reference/objects/scores/)

V17 将每个物体表示为一个节点。一次探测得到八维物理属性编码，其中两维用质量和摩擦系数辅助监督。共享的 GRU 预测运动，碰撞图利用邻居信息修正每个时刻的 SE(3) 位姿，同时估计平面位置误差。模型在本机 Isaac Sim 中采集了 2,016 个自由运动场景和 9,216 组探测与推送配对数据。在 RTX 4090 上联合训练 36,000 步后，验证集选中第 19,800 步。测试使用独立形状、随机种子和摩擦系数取值。

| 自由运动测试 | 忽略探测 | 使用探测 | 关闭图消息 | 使用探测时的平均旋转误差 |
| --- | ---: | ---: | ---: | ---: |
| 3 个物体，12 秒，96 个场景 | 107.95 mm | 78.48 mm | 83.08 mm | 86.88° |
| 5 个物体，12 秒，96 个场景 | 103.56 mm | 81.64 mm | 82.39 mm | 82.88° |
| 8 个物体，24 秒，16 个场景 | 114.48 mm | 92.83 mm | 95.36 mm | 84.77° |

前三个数值列是质心三维距离的全时段均值。自由运动的探测使用独立滑行试验中仿真器测得的位移，开环预测给定初态和后续外力。八物体测试的质量平均绝对误差为 4.26 g，摩擦系数平均绝对误差为 0.0164。图消息在三物体测试中有明确收益，五物体和八物体上的配对置信区间仍跨过零。

**长时预测仍会违反物理约束。** 八物体开环中，93.8% 的预测位姿穿入桌面超过 5 mm。事后将物体移回桌面和边界内可以消除这类穿透，但位置误差升到 96.45 mm，也没有修复旋转漂移。[物理约束复核](../reference/objects/scores/diagnostics.json)

另取前 8 个五物体场景做无标记 RGB-D 反馈。颜色区分实例，初始扫描恢复已知网格上的异形轮廓。第二次碰撞窗口的平均旋转误差，开环为 80.55°，5 Hz 视觉更新为 4.60°，保持最近观测为 4.38°，加入短时角速度外推后为 **3.40°**。交互回放展示其中的第一个场景，下载 HTML 后可本地打开并拖动时间轴。

### V18 · Franka 的 48 次配对仿真

每次最多推三次，第一次探测占用一次预算。机械臂只根据 RGB-D、已执行动作和手部累计接触冲量推断目标属性，每次推完重新观测。四种策略使用相同的 12 个布局，测试目标质量为 124–326 g。机械臂测试中的目标摩擦系数固定为 0.427，摩擦变化的泛化能力由自由运动与推板测试评估。

| 策略 | 目标质量误差 | 最终平面误差 | 10 mm 内到位 |
| --- | ---: | ---: | ---: |
| 固定首推，忽略属性响应 | 55.1 g | 8.47 mm | 9/12 |
| 固定首推，使用属性响应 | 22.9 g | 8.71 mm | 8/12 |
| 主动选择探测动作 | 27.9 g | 8.71 mm | 8/12 |
| 主动探测并惩罚预测风险 | 27.3 g | 8.95 mm | 9/12 |

固定探测后，质量估计明显改善。但这 12 个布局还没有显示出主动探测对落点精度的稳定收益。布局 05 中，风险策略低估了第三推的误差，最终偏离目标 27.63 mm，同布局主动探测策略偏离 9.32 mm。下图取自此布局的实际仿真相机。视频记录的是预先选定的布局 00。

[![布局 05 的两种控制策略与逐推偏差](../reference/objects/failure.png)](../reference/objects/scores/robot.json)

复算时在仓库根目录运行 `python -m object_lab.audit reference/objects`。脚本会校验训练数据摘要、模型选择及误差校准，并从测试记录重算碰撞、视觉和机械臂决策。

## V16 · 面对陌生形状，机械臂什么时候应该保留原计划？

[Franka 仿真视频](../reference/unified/franka.mp4) · [下载三维交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/unified/replay.html) · [完整实验报告及复现命令](UNIFIED.md) · [冻结规则](UNIFIED_PROTOCOL.md) · [统一模型权重](../reference/unified/model/) · [原始评分](../reference/unified/scores/)

V16 把自由翻滚预测和 Franka 推送规划接入同一个 GRU。训练时每一步同时抽取两类轨迹，使用同一套编码器、循环网络和位姿解码器。自由运动时输入外力，机械臂规划时输入候选推送动作及推杆与物体轮廓的相对位置。两项实验加载同一个权重文件。

本机 Isaac Sim 生成了 2,304 条 12 秒翻滚轨迹和 9,216 次推杆动作。RTX 4090 完成 6 万次更新。训练后期验证误差上升，按综合验证分数选用第 6,000 步权重。[模型和测试规则](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/902715f)在测试采集前公开。

**未知形状的范围。** 71 种异形块按旋转和镜像去重，其中 62 种用于训练、3 种用于验证，另外两组三种形状分别用于主测试和长时测试。每个物体由 5 至 7 个方块组成，可在三维空间翻转。相机先拍一张[分开放置的正向扫描图](../reference/unified/robot/scan.png)，从像素恢复轮廓。物体表面没有坐标标记。已知条件包括格距、厚度、相机标定和区分物体的纯色涂装。

[![统一模型下的 Franka 操作、三种规划策略和长时碰撞误差](../reference/unified/results.png)](UNIFIED.md)

### 重新规划能减少多少误推？

在 12 个布局上分别执行三种策略，共 36 次机械臂仿真。一次性规划保留最初的三推方案。普通闭环每推后重新计算。带保护的闭环还会模拟目标位置偏移和朝向偏差，在七种可能状态下比较新旧计划，预测收益不足时沿用上一轮动作。24 次后续决策中，它保留了 12 次原动作。

| 相同布局的最终表现 | 一次性规划 | 普通闭环 | 带保护的闭环 |
| --- | ---: | ---: | ---: |
| 平均目标误差 | 13.36 毫米 | 12.44 毫米 | **11.33 毫米** |
| 误差中位数 | 12.47 毫米 | 11.16 毫米 | 11.90 毫米 |
| 比一次性规划更差 | — | 7 次 | 5 次 |
| 比一次性规划多偏 5 毫米以上 | — | 4 次 | 2 次 |
| 最差一次增加的误差 | — | 8.47 毫米 | 10.78 毫米 |

[布局 07](../reference/unified/robot/guarded-007.json)中，保护策略保留第二推、调整第三推，最终误差从普通闭环的 14.89 毫米降到 5.53 毫米。[布局 10](../reference/unified/robot/guarded-010.json)中，模型高估了换动作的好处，最终偏差 11.71 毫米，一次性规划只有 0.93 毫米。保护策略相对普通闭环的平均改善为 1.10 毫米，配对自助抽样的 95% 区间为 −1.02 至 3.46 毫米。这批数据尚不足以证明普遍改善。两种闭环的首推动作全部一致，一次性规划在布局 06 的首推有所不同。

### 多次碰撞后，朝向预测能维持多久？

完整主测试含 128 条 12 秒轨迹。以下相机对照在每组预先指定的 8 个场景中进行。自由运动的初始位姿和速度由仿真器给出，后续从重放轨迹渲染 RGB-D 图像。每次先对更新前的预测计分，再将相机测量用于后续推演。机械臂使用仿真运行中的实时顶视相机。

| 平均位置误差 / 旋转误差 | 开环预测 | 每秒观测 1 次 | 每秒观测 5 次 |
| --- | ---: | ---: | ---: |
| 12 秒主测试 | 72.62 毫米 / 96.20° | 28.01 毫米 / 19.30° | **14.79 毫米 / 6.93°** |
| 24 秒长时测试 | 90.98 毫米 / 112.31° | 26.41 毫米 / 20.83° | **15.90 毫米 / 10.99°** |
| 长时组第二次碰撞后一秒 | 93.63 毫米 / 101.13° | 41.13 毫米 / 49.78° | **22.05 毫米 / 22.52°** |

长时组每秒观测 5 次时，直接保持最近测得的朝向可达到 9.20°，优于原网络的 10.99°。因此另行[冻结短时旋转修正规则](UNIFIED_SPIN.md)，在同一组形状上采集 8 条新随机种子的 12 秒轨迹。物体接近静止时保持朝向，腾空时按测得的角速度外推，接近着地时缩短外推时间。平均角度误差从原模型的 7.56°、保持朝向的 6.43° 降至 **5.20°**。第二次碰撞后一秒仍有 13.69° 误差。该补充实验单独计分，未改写上表结果。

下载 HTML 后可离线旋转视角、单独查看某个物体，或跳到碰撞与观测缺失的时刻。可从 `rgbd-long-002` 和 `rgbd-long-007` 检查较大的旋转偏差。运行 `python -m unified_lab.audit reference/unified` 能从数据重新计算评分和 36 次机械臂操作的决策。

## V15 · 预测下一推，观察偏差，再改动作

[Franka 仿真视频](../reference/pose/franka.mp4) · [下载三维交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/pose/replay.html) · [完整报告和复现命令](POSE.md) · [冻结规则](POSE_PROTOCOL.md) · [模型权重](../reference/pose/models/) · [全部分数](../reference/pose/scores/)

V14 的机械臂瞄准后沿固定轨迹推球。V15 把三个球换成可自由翻滚的 L、T、P 形刚体。Franka 要把黄色 L 形块的质心推到指定位置，同时尽量少碰动邻居。它先用顶视 RGB-D 估计三个物体的位姿，再用动作模型预测每种推法的后果。每一步最多比较 270 个候选动作，保留 8 条序列继续推演，最多执行三推。闭环策略每推完一次就抬手、重新观察，再决定下一推。

[![Franka 在 Isaac Sim 中推送异形块，12 个布局的终点误差和三维位姿预测曲线](../reference/pose/results.png)](POSE.md)

| 本机 Isaac Sim 中的 12 对试验 | 一次性规划 | 每推后重新规划 |
| --- | ---: | ---: |
| 最终平面距离均值 | 15.18 毫米 | **8.98 毫米** |
| 最终平面距离中位数 | 16.10 毫米 | 7.07 毫米 |
| 进入目标 10 毫米内 | 4 / 12 | **8 / 12** |
| 进入目标 20 毫米内 | 8 / 12 | 12 / 12 |

两种策略的第一推在全部 12 个布局中一致。闭环策略修改了后续全部 24 个动作，7 个布局更准，5 个变差。平均改善 6.20 毫米，按布局配对自助抽样得到的 95% 区间为 0.80 至 11.95 毫米。72 次推送都有机械臂与目标的接触记录。机械臂由关节驱动，在每次试验中连续运行。公开的[原始图像和动作记录](../reference/pose/robot/)可以离线复算决策。

在[布局 02](../reference/pose/robot/closed-002.json)，第一推后相机测得的横向位置比模型预测低约 3.6 毫米，第二推从横向偏移 28 毫米改成直推，最终误差从 26.84 降到 1.89 毫米。[布局 05](../reference/pose/robot/closed-005.json)的后两推都发生了物体间接触，重新规划后误差从 3.47 增到 10.92 毫米。这次任务只要求质心到达平面目标，未测试抓取、指定最终朝向或实体机械臂。

### 碰撞后，视觉反馈能把误差压到多低？

自由翻滚实验让三种拼块在重力、摩擦和外力脉冲下运动。联合 GRU 预测位移，另一个共享 GRU 预测相对旋转，合成为每个物体的 SE(3) 位姿。常规组和高速组各有 128 条独立的 6 秒测试轨迹。全组开环平均位置误差分别为 75.24 和 78.93 毫米，平均旋转误差仍达 83.81° 和 93.38°。相机对照取各组预先指定的前 8 个场景，两种方法使用相同的初始状态和外力。

| 同一批场景的位置误差 / 旋转误差 | 开环预测 | 每秒加入一次 RGB-D 观测 |
| --- | ---: | ---: |
| 常规组 6 秒均值，8 个场景 | 64.95 毫米 / 99.19° | **27.78 毫米 / 29.03°** |
| 高速组 6 秒均值，8 个场景 | 69.86 毫米 / 97.29° | **30.57 毫米 / 29.29°** |
| 补充测试 24 秒均值，8 个新场景 | 113.64 毫米 / 103.21° | **24.90 毫米 / 17.52°** |
| 补充测试第二次碰撞后一秒 | 101.19 毫米 / 94.81° | **45.30 毫米 / 44.78°** |
| 补充测试最后 6 秒均值 | 146.11 毫米 / 115.43° | **25.49 毫米 / 16.18°** |

第二次碰撞要求所有物体对先有连续 100 毫秒没有超过阈值的冲量。[24 秒补充测试](POSE_ENDURANCE.md)沿用冻结权重，每个场景连续经历 26 轮外力脉冲。184 次观测中有 179 次能完整更新，先给当前帧打分再修正后续预测。自由翻滚使用带有物体局部坐标编码的人工表面标记。桌面机械臂使用独立的动作模型，靠纯色轮廓、深度和已知形状定位。两项任务都依赖标定相机和已知几何。

本机 RTX 4090 用 2,112 条翻滚轨迹和 6,144 次推杆动作训练，三个网络累计更新 14 万次。训练后期验证误差上升，按验证集选取第 2,000、500 和 6,000 步的位移、旋转和动作模型。[先公开冻结模型和规则](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/468a267)，再采集正式测试数据。下载 HTML 后可离线打开 30 个场景，选择 `rgbd-endurance-000` 对比 24 秒预测，或用 `rgbd-test-004` 检查第二秒漏掉观测后的变化。运行 `python -m pose_lab.audit reference/pose` 可复算全部评分。

## V14 · 同一个球同时撞上两个邻居，误差从哪里开始？

[Franka 仿真视频](../reference/graph/franka.mp4) · [下载离线交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/graph/replay.html) · [实验报告和复现命令](GRAPH.md) · [冻结评测规则](GRAPH_PROTOCOL.md) · [两阶段训练权重](../reference/graph/models/) · [原始评测数据](../reference/graph/data/)

V13 把每一对球单独算出的冲量相加。一个球同时参与两次碰撞时，第一对球的响应会影响第二对球。V14 将这些接触放进同一组约束，迭代求解冲量。图神经网络再让相互影响的接触交换两轮信息，学习修正碰撞后的速度和当步位移。

在本机 Isaac Sim 里采集了 3,072 条四球训练轨迹和 144 条验证轨迹，每条 12 秒。RTX 4090 上的接触图网络使用 9,950 个多点接触时刻，更新了 12 万次。第二阶段用完整的 12 秒轨迹学习融合九条微扰预测，更新了 3 万次。按验证集选出第 50,000 步和第 3,000 步的权重，[公开冻结后](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/24e11e2)再采集 352 条评测轨迹。

[![机械臂推球仿真画面、多点接触误差和六物体长时漂移](../reference/graph/results.png)](GRAPH.md)

| 首次多点接触后一秒内的平均位置误差 | V13 独立接触 | V14 联合求解 | 联合求解加图网络 |
| --- | ---: | ---: | ---: |
| [四球，200 毫秒反向，126 条](../reference/graph/scores/test.json) | 90.97 mm | 2.66 mm | 2.08 mm |
| [四球，25 毫秒反向，126 条](../reference/graph/scores/rapid.json) | 91.04 mm | 2.54 mm | 1.88 mm |
| [六球，200 毫秒反向，96 条](../reference/graph/scores/star.json) | 136.75 mm | 5.39 mm | 5.19 mm |

两组四球实验共享 128 个初始布局。各有 126 条在起始 400 毫秒内符合多点碰撞判据。判据依据实测速度突变和接触距离，无法保证每个近邻都实际传递了冲量。12 秒全程统计保留全部轨迹。

**长时预测。** 在常规四球、快速反向四球和六球组中，V13 九轨迹融合的平均误差依次为 321.26、307.70 和 334.69 毫米。V14 融合并修正重叠后分别为 208.84、180.26 和 248.42 毫米。主要的短期改善来自联合求解。图网络相对单独求解器的 12 秒增益仍不确定，六球组单轨迹误差反而增加了 1.09 毫米。V14 融合后六球组的末帧误差仍达 330.19 毫米。

**视觉反馈。** 取两组四球测试中相同的前八个布局，用 RTX 相机重渲染实测轨迹。每秒用最近三帧 RGB-D 估计球心和速度，先计分再更新预测。常规组的平均误差从 237.05 降至 8.76 毫米，快速反向组从 166.74 降至 5.38 毫米。速度估计在跨越碰撞的帧间仍可能失准。

**机械臂演示。** 在回放里选择 Franka，切换 RGB、深度和接触图。机械臂根据相机观测瞄准黄球，关节驱动推杆完成推击。第 89 个物理步，传感器记录到黄球同时撞上红球和绿球。模型从推击后的三帧图像估计初态，在后续 5.93 秒中，开环、1 Hz 和 10 Hz 视觉反馈的平均误差分别为 53.75、2.48 和 0.38 毫米。该结果来自单次仿真演示。反馈用于校正物体状态，机械臂按预设动作完成推击，尚未实现根据预测重新规划。

## V13 · 连续碰撞后，世界模型还能预测多久？

[下载离线交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/impact/replay.html) · [实验与复现命令](IMPACT.md) · [评测协议](IMPACT_PROTOCOL.md) · [模型与训练曲线](../reference/impact/models/) · [三组实测轨迹](../reference/impact/data/)

本机 Isaac Sim 以 120 Hz 记录 1,920 条训练轨迹和 96 条验证轨迹，每条 10 秒。第一阶段用 147,589 条接触样本训练图模型，分别预测碰撞后的法向速度和当步位移。第二阶段用完整的 10 秒轨迹，学习在九条微扰预测分歧时如何估计位置。RTX 4090 完成 12 万和 2 万次参数更新。按验证集选出两个检查点，先[公开冻结](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/73232e3)，再采集测试轨迹。

| 10 秒内平均球心位置误差 | 已知恢复系数的校准公式 | 单轨迹模型 | 九轨迹融合并修正重叠 | 单轨迹加 1 Hz 观测 |
| --- | ---: | ---: | ---: | ---: |
| [四球，200 毫秒换向，128 条](../reference/impact/test/scores.json) | 227.14 mm | 145.38 mm | 122.29 mm | 5.08 mm |
| [四球，25 毫秒换向，128 条](../reference/impact/rapid/scores.json) | 180.90 mm | 94.77 mm | 86.10 mm | 3.93 mm |
| [六球，200 毫秒换向，96 条](../reference/impact/crowded/scores.json) | 252.80 mm | 193.50 mm | 162.53 mm | 5.77 mm |

两组四球实验共用 128 个初始布局。每 400 毫秒内，受力物体、合冲量和冲量绝对值之和一致，施力顺序不同。对快速换向组，把每 100 毫秒的力取平均会让同一个模型的误差从 94.77 增至 292.83 毫米。快速换向组的平均球速较低，不能据组间误差判定换向越快就越容易预测。

[![V13 快速反向施力的误差曲线和碰撞后下一秒的误差](../reference/impact/results.png)](IMPACT.md)

**碰撞之后。** 两对球在 400 毫秒内先后碰撞并且共用一个球，记为碰撞链。若参与球中有一个在后一次碰撞前 250 毫秒内换向，则标为叠加事件。快速组有 389 个叠加事件能跟踪到后续一秒。按场景等权计算，这一秒内的误差从校准公式的 70.13 毫米降至单轨迹的 35.47 毫米，融合并修正重叠后为 32.77 毫米。误差包含事发前已有的漂移。

**最值得看的失败案例。** 在回放里打开 `rapid-127`，第 3 个球同时靠近第 2 和第 4 个球。75 毫秒时平均位置误差仅 1.12 毫米，一秒时已到 236.14 毫米。[事后逐步检查](../reference/impact/diagnostics.json)发现，物体同时靠近两个邻居时，57 个碰撞时刻中有 21 个出现超过 50 毫米每秒的单步速度误差。孤立碰撞中为 5,568 个时刻里的 3 个。

**适用范围。** 本轮使用已知球心、初速度、质量、半径、材质编号和预设力，在无摩擦平面研究误差传播。尚未验证相机估计状态或 Franka 闭环控制。前三列从初态连续预测 10 秒。末列每秒在计分后补充带噪的位置和速度。几何修正减少重叠，无法保证整条运动轨迹满足动力学。六球组修正后的开环末帧误差仍达 320.76 毫米。

## V12 · 从一次试探预测八种未来

[下载交互回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/joint/index.html) · [实验报告与复现命令](JOINT.md) · [冻结的评测规则](JOINT_PROTOCOL.md) · [模型权重与训练记录](../reference/joint/models/)

V11 从静止状态重新施力。V12 让物体保留试探后获得的速度，从同一个运动状态预测接下来两秒。输入是 200 毫秒内的五帧标记位置和八套候选施力序列。模型先预测每种动作会带来什么结果，再根据目标位置选择方案。验证时读取对应的 PhysX 实测轨迹，中途不补充观测。

在本机 Isaac Sim 里生成 2,304 个训练面板和 144 个验证面板，分别有 4,608 和 576 条轨迹。RTX 4090 上的 GRU 完成 16,000 次更新，直接预测两个标记的位置。另一版模型完成 6,000 次更新，学习如何给 15 种阻尼假设下的物理轨迹分配权重。两版模型均按验证集误差选取检查点，在新测试轨迹采集前[公开冻结](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/6f5ee0d)。

[![V12 在常规测试中的误差和反向施力时的一次失败](../reference/joint/results.png)](JOINT.md)

| [96 个新面板，768 条候选轨迹](../reference/joint/test/scores.json) | 两秒内平均轨迹误差 | 第 2 秒末误差 | 所选方案实际距目标 | 与最优方案的平均差距 |
| --- | ---: | ---: | ---: | ---: |
| V11 无阻尼估计 | 46.82 mm | 68.72 mm | 91.54 mm | 48.62 mm |
| 联合拟合质量与阻尼 | 14.11 mm | 22.82 mm | 51.91 mm | 8.99 mm |
| GRU 直接预测 | 17.38 mm | 32.23 mm | 53.94 mm | 11.03 mm |
| 15 种假设等权平均 | 40.04 mm | 58.78 mm | 62.27 mm | 19.35 mm |
| 根据拟合残差计算固定似然权重 | 15.40 mm | 26.13 mm | 53.58 mm | 10.67 mm |
| **V12 学习物理轨迹的权重** | **12.62 mm** | **20.70 mm** | **49.63 mm** | **6.72 mm** |

用未提供给预测器的第九条轨迹生成目标。随机选方案的期望终点误差为 214.15 mm，八套方案中实际最优的平均误差为 42.92 mm。V12 在 72/96 个面板上选中了最优方案，79/96 个面板的选择与最优方案相差不超过 5 mm。这里的 5 mm 衡量选择损失。模型与联合拟合方法相比，选择损失的改善区间包含零，现有结果还不能证明规划优势稳定。

**快速反向施力暴露了长时误差。** 在[另外 96 个面板](../reference/joint/shift/scores.json)上，每 100 毫秒反向施力，幅度也更大。V12 的平均轨迹误差增至 20.39 mm，只有 36/96 个面板选出的方案与最优相差不超过 5 mm。回放器中选择 Reversals → World 004，模型选了 A，实际距目标 255.34 mm，而 F 只差 1.60 mm。

**相机迁移有明确边界。** [24 个相机案例](../reference/joint/camera/scores.json)复用 V11 的 RGB-D 跟踪结果和无阻尼机构，继续施加新动作。V12 平均误差 3.78 mm，略高于 V11 的 3.67 mm。训练使用带噪声的仿真标记坐标，模型预测单个活动面板的平面运动。尚未覆盖直接从图像学习、机械臂抓握和多物体接触。

## V11 · 轻拉 200 毫秒，能否判断面板怎么开、有多重？

[下载离线回放](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/motion/index.html) · [120 个 USD 模型](../reference/motion/test/panels.zip) · [逐例评分](../reference/motion/test/score.json) · [冻结的评测规则](MOTION_PROTOCOL.md) · [完整实验与复现命令](MOTION.md)

V10 中，评测程序预先提供了关节类型。V11 把三种机构藏在外观相同的面板后面。每组包括一个滑轨、一个左铰链和一个右铰链。先用 6 个面板开发和调试，在 GitHub 上冻结程序后，再用 8 组共 24 个新面板测试。

在 Isaac Sim 中向面板质心施加 3.6 N 的拉力，每隔 50 毫秒采集一帧 RGB-D。算法跟踪两个彩色标记，估计面板尺寸、滑动方向或转轴位置，再用已知拉力和观测位移反演质量。将估计结果写成 USD，重新加载并从静止开始，施加斜向拉力、反向力，最后撤力。下图是第一组面板的实测画面和第二次施力的轨迹。

[![同一外观下的滑轨、左铰链和右铰链](../reference/motion/group.png)](MOTION.md)

| 可用观测与估计方法 | 机构及方向正确 | 平均轨迹误差 | 误差不超过 5 毫米 |
| --- | ---: | ---: | ---: |
| 静止图像，统一假设向前滑动 | 8/24 | 74.61 毫米 | 0/24 |
| 观察 100 毫秒，估计关节 | 9/24 | 63.37 毫米 | 2/24 |
| 观察 200 毫秒，估计关节 | 24/24 | 19.58 毫米 | 2/24 |
| 观察 200 毫秒，估计关节和质量 | 24/24 | **0.73 毫米** | **24/24** |

前三组统一采用 1.1 千克。100 毫秒时有 15 个铰链转角太小，算法弃判，计为错误并用默认滑轨回放。200 毫秒时，滑轨方向平均误差为 0.26°，铰链转轴位置平均误差为 1.47 毫米，质量平均绝对百分比误差为 0.15%。轨迹误差按两处标记在 72 个物理步上的平面距离取平均。

**深度扰动暴露了局限。** 在同一批数据上追加[敏感性实验](../reference/motion/jitter/sensitivity.json)，每帧的所有有效深度统一加上一个随机偏移，帧间独立，标准差为 2 毫米。重新估计并在 PhysX 中回放后，机构仍全部判断正确，但转轴位置平均误差升至 8.54 毫米，质量误差升至 3.18%，轨迹平均误差升至 4.17 毫米，仅 16/24 符合 5 毫米标准。实验依赖标定相机、已知标记、无摩擦单自由度机构和直接施力，尚未覆盖机械臂抓握、无标记家具与真实传感器。

下载 HTML 后可断网打开。左侧查看探测阶段的五帧画面，右侧切换不同方法在另一组力作用下的运动轨迹。案例 002 展示了从证据不足到识别出左铰链的过程。

## V9 和 V10 · 多视角重建与自动功能评测

[离线三维查看器](../reference/scene/index.html) · [12 个 USD 网格](../reference/scene/meshes.zip) · [四组实测视频](../reference/scene/probes.mp4) · [评测规则](SCENE_PROTOCOL.md) · [复现和接入新算法](SCENES.md)

在本机 Isaac Sim 里搭建了 4 个开发工位和 12 个独立测试工位。每个工位 6 件物体，7 个视角用于重建，另有 2 个视角仅用于评分。先用开发集调整尺寸修正量，再冻结算法与验收标准，最后采集测试集。

重建器只读取标定深度和相机参数。它沿观测射线排除空白体素，再对三维连通区域估计位置和尺寸。开发集以台阶和立柱为附加物体，测试集换成拱架、线轴、叉形件、十字件、空心框和直角件六种形状。类别和真值几何只用于后续评测。72 个物体均匹配到重建区域，匹配依据为平面中心距离，未评估类别识别。

| 独立测试集 | 单个斜视角 | 七视角 |
|---|---:|---:|
| 整场景体积交并比 | 0.184 | 0.459 |
| 新形状所在区域体积交并比 | 0.267 | 0.889 |
| 两个留出视角的轮廓交并比 | 0.615 | 0.974 |
| 直接对重建网格落球，通过次数 | 1/12 | 12/12 |

[![封闭柜体内部被误填的剖面图](../reference/scene/reconstruction.png)](SCENES.md)

只用顶视相机时，体积交并比为 0.339。使用 6 个斜视角为 0.451。相机位置对结果有影响。七视角仍会把封闭柜体内部误判成实体，柜体区域的体积交并比仅为 0.291。

**V10 有两种不同的物理验证。** 第一种把整场景体素转成静态碰撞网格，按已知箱体位置释放球，检查能否落到正确高度并保持稳定。第二种使用给定机构类型和重建外形尺寸，在独立工装上运行以下测试。

| 自动测试 | 正常件均值 | 故障件均值 | 故障注入 |
|---|---:|---:|---|
| 抽屉开启行程 | 205.31 毫米 | 62.74 毫米 | 缩短滑轨限位 |
| 柜门开启角度 | 82.00° | 24.00° | 限制铰链角度 |
| 容器内球心高度 | 41.00 毫米 | 198.00 毫米 | 隐藏实体填充 |
| T 形推具送块的目标误差 | 0.22 毫米 | 250.00 毫米 | 移除推头碰撞 |

每类 12 组，实测 48 个参考件和 48 个正常重建尺寸件均通过，48 个故障件均未通过。该实验验证预设故障的可检测性，机构类型、关节和动作脚本均由程序提供。已知工位、标定相机和合成物体限制了结果的适用范围。

## V8 · 从单个工位开始

[Prana Labs 的 3DSceneBench](https://github.com/PranaLabs/3DSceneBench)评测编程智能体能否根据图片和任务清单，搭出一整个可复用的仿真房间。我们的项目关注机器人怎样主动探测、辨认物性、预测碰撞，并检查重建出的物体是否真的能用。V8 是最早的单工位实验，V9、V10 将它扩展到了多场景和多类功能测试。

[![从两张视图恢复车间，再用隐藏碰撞体做对照](../reference/bay/study.png)](WORKSHOP.md)

| 维度 | 3DSceneBench | 本项目 V8 |
|---|---|---|
| 评测对象 | 搭建整间仿真房间的编程智能体 | 利用已知模板和标定深度估计尺寸、位置的算法 |
| 输入 | 带相机参数的图像、房间任务清单等 | 一张俯视和一张斜视的 RGB-D 图。用深度拟合，按高度顺序赋予类别 |
| 输出 | MuJoCo 场景，有需要时附加非刚体描述 | Isaac Sim 中验证的 USD 组合及可重算的轨迹 |
| 范围 | 完整版 49 个场景、471 项任务，公开 mini 覆盖 7 个场景 | 1 个合成工位、3 个物体、1 条两阶段任务和 1 个故障对照 |
| 评价 | 外观、几何、功能三项官方评分 | 留出视角的前景重叠度、尺寸误差和实际接球、留球结果 |

三种物体都直立、与坐标轴对齐、沿横向分离，尺寸和位置由算法估计。九个尺寸的平均绝对误差为 0.422 毫米。把相同外观的箱子内部用看不见的碰撞体填实，两个版本相对参考场景的前景交并比都为 0.9979。空心箱接住球，横向移动 51.12 毫米后球仍在里面。填实的箱子没接住球，球心停在距外底面 385.00 毫米处。这里的 2/2 和 0/2 是一条任务内完成的阶段数。

[实验说明](WORKSHOP.md) · [原始视图、轨迹和 USD](../reference/bay/) · [指标](../reference/bay/metrics.json) · [离线核验器](../asset_lab/bay_audit.py)

V7 的三个单体来自[官网公开样例](https://pranalab.ai/examples)的题材。V5、V6 的 1,920 个场景是同类台面上的动力学试验，不能当作 1,920 间不同房间。项目还没有运行官方评测器，当前指标也不能换算成榜单得分。

## V7 · 三件会动的物体

[下载离线三维查看器](../reference/assets/index.html) · [实验和复现说明](ASSETS.md) · [参数化资产编辑器](CATALOG.md)

下载 HTML 后在本地打开。可以旋转初始模型、拆分部件、切换碰撞几何，再选择录像查看与时间轴同步的测量曲线。三个场景均为本项目原创资产，在本机 Isaac Sim 中运行。

| 录像 | 实测 | 模型边界 |
|---|---|---|
| [床幔](../reference/assets/canopy/demo.mp4) | 顶起 345.83 毫米，释放后相对静止形态的均方根偏移为 0.50 毫米 | 自编布料求解器，球的运动由脚本指定 |
| [唱机](../reference/assets/player/demo.mp4) | 开盖 64.92°，转盘峰值 33.33 转/分，唱臂摆动 29.00° | PhysX 三个转动关节，未模拟唱针读槽 |
| [辣椒盆栽](../reference/assets/pepper/demo.mp4) | 盆体移动范围 142.45 毫米，反向滑动的位移预测误差为 0.102 毫米 | PhysX 盆体带动茎叶近似弯曲，仅测一个花盆和两次等幅反向冲量 |

编辑器可以设置收纳箱、工作台和置物架的尺寸与质量，导出 USD、URDF 与参数清单。三个默认 USD 在 Isaac Sim 中通过自由跌落测试，球落入了空心收纳箱。URDF 已检查结构，尚未做动力学验证。

## V5 和 V6 · 从 RGB-D 预测连续碰撞

[Franka 击球视频](../reference/visual/franka/demo.mp4) · [交互回放](../reference/visual/replay.html) · [训练与复现说明](VISUAL.md) · [确认集结果图](../reference/visual/results.png)

机械臂根据相机定位击出长方形滑块，引发它与两个圆盘、一个正方形滑块之间的连续碰撞。物体在平面内自由移动和旋转，三组质量、摩擦和恢复系数随机分配。仿真共生成 1,920 个场景，其中 448 个采集了 RGB-D。接触模型、速度估计、多步微调和材质分类合计训练了 146,000 步。

冻结预测方法后又生成了 128 个场景，其中 114 个发生连续碰撞。下表从第二次碰撞开始统计四个物体的平均中心误差，每个场景权重相同。

| 观测方式 | 对照 | 改进方法 |
|---|---:|---:|
| 只看最初四帧，随后开环预测 3.9 秒 | 单步模型 123.03 毫米 | 16 条轨迹的几何中位数 109.95 毫米 |
| 每秒校正 10 次，每次校正前计分 | 阻尼自由运动 1.86 毫米 | 已知材质的接触模型 1.04 毫米 |

10 Hz 校正对应向前预测 1 到 3 帧。开环预测到最后一帧仍有明显漂移。单次 Franka 仿真中，轨迹中位数也输给了单步模型。仅凭运动辨认材质在确认集上的准确率为 80.47%，在这次机械臂击球中只认对了 4 个中的 1 个。

## V2 和 V3 · Franka 视觉探测与接触控制

沿用 Franka 空气曲棍球项目的顶视跟踪与击球思路。640 × 360 的 RTX 相机采集 RGB-D，机械臂根据视觉位置接近滑块，执行固定试推。系统把 60 Hz 的视觉位移与 240 Hz 的手部接触冲量结合，在线估计质量和有效滑动摩擦系数。用 168 次独立标定训练的响应模型选择推板速度，每次停下后重新定位。一次任务内保留滑块的位置，最多追加两次推送。

目标是前进 140 毫米。沿推送方向误差不超过 12 毫米，侧向漂移不超过 10 毫米，每次推送都发生接触，至少追加一次推送，且最后 24 个物理采样点的速度都低于 10 毫米每秒，才算成功。两种策略都试推和使用视觉反馈，对照组始终使用标定集的参数中位数。

| 测试 | 固定参数命中 | 在线辨识命中 | 固定参数平均纵向绝对误差 | 在线辨识平均纵向绝对误差 |
|---|---:|---:|---:|---:|
| [首轮，每次观测渲染 3 次](../reference/franka/initial/summary.json) | 4/12 | 1/12 | 14.17 mm | 20.27 mm |
| [同一批物体，渲染 5 次](../reference/franka/summary.json) | 4/12 | 12/12 | 14.00 mm | 1.12 mm |
| [全新物体，渲染 5 次](../reference/franka/confirm/summary.json) | 4/12 | 12/12 | 14.23 mm | 1.77 mm |

首轮每帧都找到了滑块，但部分图像滞后，辨识结果随之偏离。在物理时钟暂停期间多渲染两次后，原样本的试推阶段纵向定位平均误差从 1.06 毫米降至 0.24 毫米。GPU 负载未固定，图像曝光时间也没有单独测量。同组复测只能说明工程修改后的表现。第三轮使用新的随机种子和物体，质量与摩擦系数的平均绝对百分比误差分别为 6.78% 和 3.08%。

在[接触回放](../reference/franka/inspect.html)选择 **03 → Online identification → Probe**，拖到 250 毫秒。两次仿真的实际位移都约为 29 毫米，相机读数分别为 23.6 和 28.6 毫米。图中展示采样请求时刻对应的图像读数。视频展示的是单独录制的演示场景。

[实验协议](FRANKA.md) · [Panda 模型准备](PANDA.md) · [成对实验表](../reference/franka/paired.csv)

## V4 · 多物体世界模型与长时预测

本阶段单独使用 Isaac Sim 的 PhysX 生成 1,056 个平面场景，共 190,080 次状态转换。物体是质量和半径不同的无摩擦球体。模型输入初始位置、速度、质量、半径及未来已知的外部冲量。一个共享神经网络预测成对物体是否碰撞、接触时刻和交换的冲量，解析模型处理自由运动和墙壁反弹。

训练集包含 768 个有 2 至 4 个物体的场景。先完成 10 万步成对碰撞训练，再用 4、8、16、32 步的连续预测窗口追加 2,000 步训练。按 96 个验证场景的 3 秒平均位移误差选择检查点，多步训练前后分别为 21.13 和 18.57 毫米。测试阶段连续预测 180 步，过程中不读取真实轨迹。

| 每组 64 个新场景 | 1 秒误差 | 3 秒误差 | 6 秒误差 | 忽略物体间碰撞时的 6 秒误差 |
|---|---:|---:|---:|---:|
| 4 个物体 | 5.28 mm | 81.67 mm | 290.30 mm | 466.49 mm |
| 6 个物体 | 11.47 mm | 135.60 mm | 437.29 mm | 517.41 mm |
| 8 个物体 | 9.06 mm | 162.68 mm | 459.76 mm | 542.92 mm |

这里的误差按指定时刻各物体中心的欧氏距离取平均。在[多物体回放](../reference/world/replay.html)选择 **6 → Case 00**，3 秒时模型误差仅 4.8 毫米，但 6 秒时误差已经超过对照组。连续碰撞会放大早期偏差。当前只验证了固定物理条件下物体数量的变化，尚未验证新形状、复杂摩擦、从视频直接预测或真实硬件。

[训练与恢复命令](WORLD_MODEL.md) · [模型代码](../world_lab/model.py) · [训练记录](../reference/world/learning.json) · [多步训练记录](../reference/world/unroll.json)

## V1 · 从已知推力反演物理参数

[已有研究](V1.zh-CN.md)用已知质心力和带噪位移，分离参数辨识与控制误差。Isaac Sim 与 MuJoCo 合计记录 8,064 次目标推送，包含分布外失效案例。[一页研究简介](../output/pdf/Probe-to-Push.pdf) · [交互回放](../reference/replay.html)

## 本地核验

下载 HTML 文件后直接在浏览器中打开即可交互。下载完整仓库后，在项目根目录用 Python 3.12 和 PowerShell 执行以下命令。

```powershell
python -m pip install -r requirements-world.txt
$env:PROBE_PYTHON = (Get-Command python).Source
.\run.ps1 -Mode Verify
```

V23 至 V28 的 CPU 复算需要 PyTorch。可按阶段单独验证，也可复算早期世界模型。

```powershell
python -m coupled_lab.audit reference/coupled
python -m implicit_lab.audit reference/implicit
python -m recursive_lab.audit reference/recursive
python -m world_lab.evaluate reference/world/data reference/world reference/world --check
```

仿真与分析使用不同的 Python 环境。训练数据已经入库，可以在没有 Isaac Sim 的机器上训练 V4。若要重新生成场景，请按各阶段的说明设置 SDK 路径。所有结果均来自自建仿真场景，未参加 3DSceneBench 官方评测。
