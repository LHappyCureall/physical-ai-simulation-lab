# Physical AI Simulation Lab · 物理仿真实验室

[项目主页](../README.md) · [机械臂视频](../reference/franka/demo.mp4) · [接触试验回放](../reference/franka/inspect.html) · [多物体世界模型回放](../reference/world/replay.html)

这套实验从两个问题出发。机器人能否试推一次就判断物体有多重、多难推动？学过少量物体之间的碰撞后，能否预测更多物体在未来几秒内的运动？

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
python -m pip install -r requirements.txt
$env:PROBE_PYTHON = (Get-Command python).Source
.\run.ps1 -Mode Verify
```

如需从已公开的权重重算模型预测，再执行以下命令。

```powershell
python -m pip install -r requirements-world.txt
python -m world_lab.evaluate reference/world/data reference/world reference/world --check
```

仿真与分析使用不同的 Python 环境。训练数据已经入库，可以在没有 Isaac Sim 的机器上训练 V4。若要重新生成场景，请按各阶段的说明设置 SDK 路径。所有结果均来自自建仿真场景，未参加 3DSceneBench 官方评测。
