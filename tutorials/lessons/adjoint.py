"""Differentiate through a contact solve"""
import math
from .krylov import pcg, problem, solve


def objective(push, log_k=math.log(100.)):
    u, contacts = problem(math.exp(log_k), push)
    x, active, _, _ = solve(u, contacts)
    # Bring the upper plate's vertical speed near -0.12 and damp its spin.
    target = -.12
    loss = .5*((x[-2]-target)**2+.2*x[-1]**2)
    grad = [0.]*(len(x)-2)+[x[-2]-target, .2*x[-1]]
    adj, _ = pcg(active, grad)
    # F=x-u+sum k_i (g_i+B_i x) B_i^T. Both input derivatives use one adjoint.
    dpush = -adj[-2]
    dlog = -sum(r.weight*(r.gap+r.apply(x))*r.apply(adj) for r in active)
    return loss, (dpush, dlog), tuple(r.terms for r in active)


def compare(push, step):
    log_k = math.log(100.)
    loss, exact, active = objective(push, log_k)
    result = []
    for j, name in enumerate(("push", "log stiffness")):
        high = [push, log_k]
        low = high.copy()
        high[j] += step
        low[j] -= step
        plus, _, right = objective(*high)
        minus, _, left = objective(*low)
        result.append((name, exact[j], (plus-minus)/(2*step), left == active == right))
    return loss, result


def configure(parser):
    parser.add_argument("--step", type=float, default=1.e-4, help="Centered difference half-width")


def run(args):
    if not 1.e-6 <= args.step <= 1.5:
        raise ValueError("Choose step from 1e-6 to 1.5")
    push = .65
    loss, rows = compare(push, args.step)
    for name, exact, fd, same in rows:
        if args.step == 1.e-4 and (not same or abs(exact-fd) > 1.e-7):
            raise ValueError("Gradient check failed on the default branch")
        print(f"{name:13}   adjoint {exact:+.7f}   centered {fd:+.7f}   same contacts {same}")
    updated = push-rows[0][1]
    trial = objective(updated)[0]
    if trial >= loss:
        raise ValueError("The control step did not lower the loss")
    print(f"Push {push:.4f} -> {updated:.4f}   loss {loss:.6f} -> {trial:.6f}")
