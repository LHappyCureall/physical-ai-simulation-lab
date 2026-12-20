# Recompute a Franka benchmark · 用普通 Python 复算机械臂实验

[Download the starter ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip) · [Full study](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN.md)

Save the ZIP and use Python 3.10 or later. The commands work offline. All dependencies are in the standard library. Run the archive as a Python program or unzip it and run `python __main__.py`. Open the extracted `inspect.html` in a browser to step through the same 104 layouts.

下载压缩包，在下载目录用 Python 运行下方第一条命令。无需安装 Isaac Sim、PyTorch 或其他依赖。解压后双击 `inspect.html`，可按推进行程对比两个控制器。只复算已记录的物理轨迹和计时样本，不会重新运行物理引擎。

```sh
python franka-starter.zip
python franka-starter.zip --drift-mm 21
python franka-starter.zip --goal-mm 8
```

## First result

The first command should print **46/104 for V46** and **33/104 for V48**, followed by PASS. A pass requires the target to finish within 10 mm and both neighbors to remain within 20 mm of their own start at every 240 Hz sample. Search p95 is recalculated from measured planning times on the original machine. Running the script does not measure your computer's planning speed.

## Three things to try

1. Open Low 000 at push four. The target ends inside the goal. Check which neighbor displacement prevents a pass. Change the drift limit to 21 mm and count the additional passes. Keep this sensitivity calculation separate from the official results.
2. Compare High 000 before and after the second push. The robot spends one action on an obstacle. Follow the next two predicted and measured endpoints.
3. Select **Only V46 passed**. Identify the first push where the two routes diverge. Try to distinguish an early stop from a command that misses its forecast. Include the layout ID, push, thresholds and outcome when reporting a finding.

## What the archive contains

* `xy.bin` stores a row for each measured tick, including the initial state. Each row is six little-endian float32 values in meters in target X/Y, near neighbor X/Y, far neighbor X/Y order.
* `trials.json` lists the number of ticks per trial, the goal in meters, original search timings in milliseconds and reference checks. The motion records follow V46 then V48 in list order. A checksum detects changed motion bytes.
* `__main__.py` computes both scores directly from positions. `inspect.html` uses a simplified display path with measured stroke endpoints. Peak displacement uses the complete trajectory.

From a full checkout, regenerate the bundle with `python -m tools.return_starter` after scoring. The builder verifies the hashes of the source captures. For full policy replay see [the protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RETURN_PROTOCOL.md).
