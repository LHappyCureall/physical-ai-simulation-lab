# 04 · Solve contact with Newton–Krylov

**V19–V24 · Coupled contact equations**

[Previous](03-rotation.md) · [Course](README.md) · [Source](lessons/krylov.py) · [Next lab](05-adjoint.md)

Independent impulses become unreliable when several contacts share one body. Build a small coupled problem and test whether a preconditioner changes its solution.

## Run the numerical experiment

```sh
python lab.py 4
```

A representative run reports the following work. The last few digits and Krylov counts can vary with floating-point arithmetic.

```text
identity   Newton 4   PCG 51   active 11   residual 1.8e-12
diagonal   Newton 4   PCG 67   active 11   residual 1.6e-12
block      Newton 4   PCG 24   active 11   residual 9.7e-15
```

Each method must reach a gradient norm below $10^{-9}$ and agree with the preceding root to $10^{-8}$. PCG denotes the total number of preconditioned conjugate gradient iterations across all Newton steps.

## Build a contact potential

Eight teaching plates each have two mass-normalized speeds, vertical translation and rotation. A row $B_i$ maps the 16 speeds $x$ to a normal point speed. Its two local coefficients represent translation and a signed lever arm. A pair row combines two plates. Eight support rows and seven pair rows give 15 possible contacts. The raw incoming speeds are $u$. A positive gap bias $g_i$ is expressed in speed units.

Use $s_i=g_i+B_i x$ and minimize the compliant potential

$$
\Phi(x)=\tfrac12\|x-u\|^2+
\tfrac12\sum_i k_i\min(0,s_i)^2 .
$$

Only rows with $s_i<0$ are active. For this active set $\mathcal A$ the gradient and generalized Hessian action are

$$
F=x-u+\sum_{i\in\mathcal A} k_i s_i B_i^\top,\qquad
Hv=v+\sum_{i\in\mathcal A} k_i B_i^\top(B_i v).
$$

The identity term makes $H$ positive definite. This property permits conjugate gradients. The `hessian` function computes products using sparse rows without building a global dense matrix.

## Follow one Newton step

1. Evaluate the potential, gradient and active rows at the current iterate.
2. Use PCG to solve $H d=-F$. The block preconditioner keeps the two-by-two principal block of each plate. Apply its inverse to the residual at every iteration. The matrix product still couples different plates.
3. Try $x+\alpha d$, starting with $\alpha=1$. Halve the step until the potential satisfies the Armijo decrease test. Recompute the active set at the accepted iterate.

The gap penalty permits finite normal compliance. The solver uses a one-sided derivative at switches. A small gradient residual alone says little about the realism of the assumed contact geometry.

## Exercise · Increase stiffness

```sh
python lab.py 4 --stiffness 1
python lab.py 4 --stiffness 1000
```

Record the outer and inner work separately. On the reference run, block PCG took 14 iterations at the lower stiffness and 34 at the higher one. Why can simple diagonal scaling take more iterations than no scaling? Inspect the large off-diagonal coupling between translation and spin on each support. Multiplying each component by a separate number cannot remove this coupling.

## Project connection

[V19–V20](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/CONSTRAINED.md) introduce physics constraints. [V21–V22](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/SPATIAL.md) use six-dimensional rigid-body motion and a projected contact map. [V23–V24](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RECURSIVE.md) feed solved state into future steps. This lesson uses a reduced frictionless potential. It also introduces the block idea developed in [V27](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/coupled_lab/solver.py), where each body has six coupled components.
