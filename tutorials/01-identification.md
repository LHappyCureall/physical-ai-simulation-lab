# 01 · Identify mass and friction from a push

**V1–V4 · Inverse dynamics**

[Course](README.md) · [Source](lessons/probe.py) · [Next lab](02-rgbd.md)

A box starts at rest. You can observe its position for 300 ms after applying a known force. Can those observations tell you how hard to push after a reset?

## Run the synthetic experiment

```sh
python lab.py 1
```

```text
Estimated mass 0.2512 kg   friction 0.1968
Command 6.086 N   signed error -2.81 mm
```

The hidden slider in this exercise has mass 0.250 kg and friction coefficient 0.200. The observer receives 18 positions at 60 Hz with independent Gaussian noise of standard deviation 0.5 mm. A fixed seed makes this example repeatable. The negative final error means the box stopped short of its 350 mm goal.

## Turn position into a linear fit

The pulse has force $F=5$ N and duration $T=0.05$ s. Write $a=F/m$, $b=\mu g$ and $q=\min(t,T)$. While the box slides forward, integration gives

$$
x(t)=a\,q(t-q/2)-b\,t^2/2.
$$

1. For each measured position, form the row $[q(t-q/2),-t^2/2]$ of a two-column matrix $A$.
2. Solve $A^\top A\,[a,b]^\top=A^\top x$ by accumulating five scalar sums. See `identify`. The original mass and friction follow from $m=F/a$ and $\mu=b/g$.
3. Reset and choose a new force. During the powered segment the net acceleration is $a-b$. After release the box coasts until friction cancels its velocity. The total distance is $d=aT^2(a/b-1)/2$. Invert that relation for the new command

$$
F_{\rm new}=\frac{m}{2}\left(b+\sqrt{b^2+8bd/T^2}\right).
$$

The code checks the predicted stopping distance with the fitted parameters, then executes the command using the hidden parameters.

## Exercise · Remove a source of information

```sh
python lab.py 1 --noise-mm 0
python lab.py 1 --noise-mm 2
```

Zero noise recovers the hidden pair and a 6.110 N command. At 2 mm noise the signed error is approximately −11.63 mm. Now change the list of times to the first three samples only. Why does the fit reject the data?

**Check your reasoning.** During the pulse $q=t$, so the two columns differ only by a sign. Only $a-b$ is identifiable. Coasting observations change the first column and restore rank.

## Limits and project connection

This one-dimensional fit assumes the box keeps sliding through the observation window. A stuck or early-stopping box requires a different branch. The [V1 inverse dynamics protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/PROTOCOL.md#inverse-dynamics) handles a discrete stop and studies noisy observations across many simulated objects. [V2–V3](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/FRANKA.md) introduce probing and Franka control. [V4](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/WORLD_MODEL.md) extends the question to multiple moving objects.
