# 05 · Differentiate through a contact solve

**V25–V30 · Implicit gradients and control**

[Previous](04-newton-krylov.md) · [Course](README.md) · [Source](lessons/adjoint.py) · [Next lab](06-mpc.md)

Suppose the final plate moves too quickly. Which change to the incoming push would reduce the error? Use the converged root and one extra linear solve to obtain two derivatives.

## Run the gradient check

```sh
python lab.py 5
```

```text
push            adjoint +0.1187976   centered +0.1187976   same contacts True
log stiffness   adjoint -0.0000643   centered -0.0000643   same contacts True
Push 0.6500 -> 0.5312   loss 0.041408 -> 0.028536
```

The numerical fixture is [the exact solver from Lab 4](lessons/krylov.py). It uses dimensionless, mass-normalized inputs. The push $p$ subtracts from the last plate's incoming vertical speed. All contact weights scale with $\exp(\eta)$, where $\eta$ is log stiffness.

## Differentiate the root

Let $F(x,\theta)=0$ be the stationarity equation. The loss on the last plate is $\ell=\tfrac12[(v+0.12)^2+0.2\omega^2]$. On a fixed branch, differentiate the root and solve

$$
H\,dx=-F_\theta\,d\theta,\qquad
H^\top\lambda=\nabla_x\ell,\qquad
\frac{d\ell}{d\theta}=-\lambda^\top F_\theta .
$$

Here $H=F_x$ is symmetric positive definite. Reuse the existing matrix-free block PCG routine. No derivatives of the line search or individual Krylov iterations are needed.

* The input enters as $u_{\rm last}=u_0-p$, so $F_p$ has a single positive entry. The push derivative is the negative of the corresponding adjoint component.
* Every active weight satisfies $dk_i/d\eta=k_i$. Thus $d\ell/d\eta=-\sum_{i\in\mathcal A}k_i s_i B_i\lambda$. Both derivatives use the same adjoint.

The check independently resolves the nonlinear system at $\theta+h$ and $\theta-h$ for each variable. At $h=10^{-4}$ it requires identical active rows and absolute derivative error below $10^{-7}$. The final control update takes one unit step along the negative push derivative and checks for lower loss.

## Exercise · Cross a contact switch

```sh
python lab.py 5 --step 1
```

The push difference now reports `same contacts False` and about 0.10230. The adjoint remains about 0.11880. The centered estimate spans two branches. The log-stiffness estimate can also move even when the active rows at the endpoints agree. Large steps incur ordinary truncation error, and matching endpoint sets alone cannot guarantee an unchanged branch everywhere between them.

## Limits and project connection

This example checks one smooth branch of a compliant model. It offers no global derivative guarantee at a contact switch. The toy uses exact active rows at convergence, one time step and no actuator constraints.

The [V25 implicit solve](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/IMPLICIT.md#differentiable-multipoint-solve) includes tangential contact. [V27–V28](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/COUPLED.md#v27-numerical-method) introduce adaptive accuracy and preconditioning inside control. [V29–V30](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/ADJOINT.md) propagate gradients through longer trajectories and compare real search timings in simulation.
