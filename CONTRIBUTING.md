# Contributing to Physical AI Simulation Lab

A useful first contribution is a [reproduction report](https://github.com/LHappyCureall/physical-ai-simulation-lab/issues/new?template=reproduction.md). You can also [report a bug](https://github.com/LHappyCureall/physical-ai-simulation-lab/issues/new?template=bug.md), improve a tutorial, add a focused test or compare a controller with its baseline. Use the [experiment index](docs/EXPERIMENTS.md) to find the report, score and data for a particular version. See the [reuse and citation notes](docs/REUSE.md) when sharing project material.

## Start with one recorded trial

The [Franka starter](examples/franka/README.md) runs offline with Python 3.10 or later. From a checkout, run the following command. With just the downloaded ZIP, omit `examples/`.

```sh
python examples/franka-starter.zip
```

The default run should print **V46 46/104** and **V48 33/104**, followed by `PASS`. Both controllers faced the same 104 layouts. Their scores in other studies can differ because the layouts and comparators change.

For a first investigation, unzip the starter, open `inspect.html` and step through **Low 000**. Look at the target after push four and the largest neighbor displacement during the entire trial. Then run `python examples/franka-starter.zip --drift-mm 21`. Which outcomes change? Report this as a sensitivity check alongside the original 20 mm result.

The default V48 task requires the target to finish within 10 mm of its goal. Both neighbors must stay within 20 mm of their own starting positions at every 240 Hz sample. The starter reads recorded motion and timings. Its printed p95 describes searches on the capture host. For other tasks use the thresholds from the corresponding report.

## Choose an environment

| Work | What you need | First check from the repository root |
|---|---|---|
| Docs, links or the starter | Python 3.10+ standard library and a complete checkout | `python -B -m tools.community_check` |
| Guided exercises | Python 3.10+ and the [tutorial bundle](tutorials/README.md) | `python tutorials/labs.zip` |
| V48 scoring | A separate Python 3.12 environment with [analysis dependencies](requirements-world.txt) | `python -m unittest discover -s tests -p "test_return_score*.py"` |
| Replay the V48 planner | The analysis environment and C++17-capable `g++` on PATH | `python -m return_lab.replay reference/return` |
| Fresh robot capture | Isaac Sim's own Python launcher and [Franka assets](docs/PANDA.md) | Follow the [V48 capture instructions](docs/RETURN.md#verify-and-reproduce) |

For analysis, activate a fresh Python 3.12 virtual environment and run `python -m pip install -r requirements-world.txt`. Keep the simulator's Python environment separate. The full test suite includes native contact verification. The video tools also use FFmpeg.

The community check resolves local links, checks the tutorial archive and recomputes the starter results for all 208 trials. It compares the final errors and peak displacements with the values in the website explorer. It skips external sites and raw Isaac Sim recordings. For a full physical audit of V48 use `python -m return_lab.score reference/return`. This checks capture hashes and reprocesses the stored sensor evidence. The [protocol](docs/RETURN_PROTOCOL.md) explains the separate replay and scoring steps.

## Share a result people can check

* Give the commit or downloaded archive, command, Python version and operating system. A reproduction that matches the report is useful too.
* For a discrepancy, include the experiment, split, layout ID, controller and first differing stroke. Report values with units, thresholds and denominators. Include hardware and software versions when they affect timing or simulation.
* For a method comparison, hold out the evaluation layouts, run both policies on matched resets and retain failures and early stops. Distinguish observations, model predictions and hypothetical alternatives. Explain any protocol changes.
* Put new captures in a fresh folder under `runs/`. It is ignored by Git. Keep generated assets, caches and raw training runs out of routine patches. Share a small example or a command that regenerates the evidence. Remove private machine paths and credentials from logs.

## Open a pull request

Describe the question, the change and the evidence in the [pull request template](.github/pull_request_template.md). Run the checks that exercise the changed code. For a scoring fix, a small synthetic trace showing the old and corrected behavior makes review easier. If you change a result, identify the affected report, baseline and saved outputs. Mention any relevant checks you could not run and why.
