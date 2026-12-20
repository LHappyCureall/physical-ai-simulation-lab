# 03 · Predict collisions and rotation

**V11–V18 · Contact graphs and pose**

[Previous](02-rgbd.md) · [Course](README.md) · [Source](lessons/rotation.py) · [Next lab](04-newton-krylov.md)

Three bodies form a chain. The first body strikes the second, which then hits the third. How far can an angular error grow after the contacts have ended?

## Run the synthetic collision chain

```sh
python lab.py 3
```

```text
Impulses 0.0890, 0.0559 N s   dissipated 0.0299 J
Middle spin -10.523 rad/s   yaw errors 2.02, 20.16 deg
```

The masses are 0.24, 0.20 and 0.30 kg. Body A approaches at 0.8 m/s and both other bodies start at rest. The first collision lies 18 mm above the centerline. The next lies 9 mm below it. Each body has $I=m(0.001\ {\rm m}^2)$ about the vertical axis.

## Derive one graph edge update

The point on a body at signed Y offset $r$ has X speed $v-r\omega$. Compute the closing speed $c$ by subtracting the second point's speed from the first. An X-directed impulse of magnitude $J$ changes the two point speeds in opposite directions. With restitution $e=0.35$, the required impulse is

$$
J=\frac{(1+e)\max(0,c)}{1/m_A+1/m_B+r_A^2/I_A+r_B^2/I_B}.
$$

The first body receives $j=-J$ and the second receives $j=J$. Update each body's $v$ by $j/m$ and $\omega$ by $-rj/I$. The second edge must consume the first edge's updated velocity and spin. Both impulses act at a common world point for each pair. The code checks total X momentum, angular momentum about the origin and non-increasing kinetic energy.

The second model overestimates every inertia by 5%. Compare the middle body's predicted and true yaw after coasting for 0.1 and 1.0 s. Wrap the angle difference to the principal interval before measuring its magnitude.

## Exercise · Change the contact height

```sh
python lab.py 3 --arm-mm 0
python lab.py 3 --arm-mm -18
```

At zero offset the impulses remain nonzero but all spin disappears. Reversing the offsets reverses the spin while leaving the impulse magnitudes unchanged. Explain this with the squared terms in the denominator and the signed torque update.

## Limits and project connection

This example prescribes two sequential contacts with frozen offsets. There is no detection stage, tangential impulse or simultaneous solve. Lab 4 couples multiple contacts in one solve.

[V11](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/MOTION.md) and [V12](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/JOINT.md) use probe motion to forecast later actions. [V13](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/IMPACT.md) and [V14](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/GRAPH.md) investigate coupled collisions and graph updates. [V15](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/POSE.md) adds spatial poses, [V16](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/UNIFIED.md) studies markerless visual feedback, and [V17–V18](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/OBJECT.md) introduce object-centric physical identification.
