# 06 · Plan and replan a Franka push

**V31–V40 · Receding-horizon control**

[Previous](05-adjoint.md) · [Course](README.md) · [Source](lessons/mpc.py) · [Next lab](07-paired-trials.md)

The target must advance 100 mm. A neighbor blocks its path, and the actuator travels only 80% of the requested distance. Can the same planner recover if it receives a new image after every push?

## Run the synthetic tabletop model

```sh
python lab.py 6
```

```text
Plan once   clear,x20,x40,x40   error 20.0 mm   drift 12.8 mm   pass False
Replan      clear,x40,x40,x40   error 4.0 mm   drift 12.8 mm   pass True
```

The Franka task motivates this small planar model. A command produces a prescribed displacement. No arm joints, robot assets or PhysX engine run here. The target starts at $(0,0)$ and the one movable obstacle starts at $(55,9)$ mm. Their centers must stay at least 20 mm apart. The obstacle can slide only along Y and must remain within 20 mm of its own reset.

## Read the controller

1. **Sense.** Use the [Lab 2 pinhole model](lessons/rgbd.py) with a calibrated 500 mm viewing distance and a focal length of 500 pixels. Rounding a projected pixel gives 1 mm position resolution. In this fixture there is no occlusion.
2. **Propose.** Search sequences up to four strokes long within a total budget of five. Options are a 16 mm obstacle clearance move, target side steps of ±26 mm and forward pushes of 10, 20, 30 or 40 mm. Every feasible prefix can terminate the search. The initial predicted travel gain is one.
3. **Reject collisions.** Let $r$ be the initial relative center vector and $d$ its change during a linear stroke. The smallest separation occurs at $t=\mathrm{clip}(-r^\top d/\|d\|^2,0,1)$. Use $t=0$ for zero motion. Checking $\|r+td\|$ catches paths whose endpoint checks would miss an intersection.
4. **Choose.** Minimize terminal distance in mm plus 0.4 per stroke and 0.05 per mm of additional obstacle motion. The simulator rejects a stroke if the actual straight path violates a constraint.
5. **Update.** Execute only the first stroke, infer the last stroke's gain from measured displacement divided by commanded travel, then search again. Compare this with executing the first queue unchanged.

In the default case the preplanned 100 mm of forward motion produces 80 mm. After feedback, three 40 mm pushes travel 96 mm. The 4 mm error meets the 10 mm tolerance. Both plans move the obstacle 12.8 mm. The comparison bundles replanning, state updates and a gain estimate, so it cannot isolate which component mattered most.

## Exercise · Lock the obstacle

```sh
python lab.py 6 --locked
python lab.py 6 --locked --gain 0.65
```

At gain 0.8, replanning finds `down,x40,x40,x40,up` and finishes 4 mm away with zero obstacle drift. At gain 0.65 the same five-stroke budget is inadequate for the selected route. Inspect the residual lateral error. A failure in this finite action library leaves open whether a continuous planner could succeed.

## Project connection

[V31–V32](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/SHOOTING.md) introduce warm starts and multiple shooting. [V33–V34](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/FIDELITY.md) screen candidates cheaply before detailed verification. [V35–V36](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REACH.md) study reachability and learned action values. [V37–V38](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/SEQUENCE.md) compare obstacle moves and detours. [V39–V40](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/HORIZON.md) check neighbor travel throughout real simulated strokes. Those experiments include physical interactions and two neighbors. Lab 7 audits the later recorded controller trials.
