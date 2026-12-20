# 02 · Reconstruct a scene from RGB-D

**V5–V10 · Geometry and function**

[Previous](01-identification.md) · [Course](README.md) · [Source](lessons/rgbd.py) · [Next lab](03-rotation.md)

A bin reconstruction can look almost right and still intercept an object placed above its opening. Test the same geometry with an overlap score and a point probe.

## Run the synthetic camera rig

```sh
python lab.py 2
```

```text
1 view(s)   IoU 0.602   descent 0 cm   usable False
5 view(s)   IoU 1.000   descent 7 cm   usable True
```

The scene is a $13^3$ grid at 1 cm pitch. Four views look in from opposite sides along X and Y. A fifth looks down from above. The data are generated in memory. Each occupied center contributes RGB and optical-axis depth to its nearest pixel. The nearest depth wins. The estimator uses only depth.

## From a depth pixel to free space

For a camera with focal length $f$ and principal point $(c_x,c_y)$, the camera coordinates at optical depth $z$ are

$$
(X,Y,Z)=((u-c_x)z/f,\ (v-c_y)z/f,\ z).
$$

The `unproject` helper implements that equation. Lab 6 uses it to recover push positions. Here the inverse operation in `pixel` projects each candidate voxel into every camera. `carve` discards a voxel when a view sees empty background on its ray or when its depth is in front of the nearest recorded surface. Cells behind that surface remain possible until another view rules them out.

Compare the estimate $E$ with the known synthetic solid $S$ using $\lvert E\cap S\rvert/\lvert E\cup S\rvert$. Only after reconstruction does the evaluator use $S$. The function test independently probes the center column from the rim down to the highest occupied voxel. This classroom bin passes if the probe descends at least 6 cm and finds support.

## Exercise · Predict the effect of the top view

```sh
python lab.py 2 --views 4
```

Four views give IoU **0.990** yet the probe descends only **1 cm**. Identify the first apparent obstruction with `drop`. Add the top view and trace the same ray. The first recorded surface now lies at the bin floor. A few wrongly occupied interior cells have a large effect on this task.

## Limits and project connection

Voxel centers are idealized samples. An empty synthetic pixel counts as known free space. A real depth sensor can also return no measurement on a reflective surface. A point probe checks neither ball radius nor stability under gravity.

[V5–V6](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/VISUAL.md) use image observations for collision prediction. [V7 assets](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/ASSETS.md) and [V8 container trials](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/WORKSHOP.md) distinguish object appearance from physical function. The [V9–V10 protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/SCENE_PROTOCOL.md) uses seven fitting views, two withheld views and physical tests on reconstructed geometry.
