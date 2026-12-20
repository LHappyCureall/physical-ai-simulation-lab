"""Solve contact with Newton-Krylov"""
import math
from dataclasses import dataclass


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def norm(x):
    return math.sqrt(dot(x, x))


def add(x, y, scale=1.):
    return [a+scale*b for a, b in zip(x, y)]


@dataclass(frozen=True)
class Row:
    weight: float
    gap: float
    terms: tuple

    def apply(self, x):
        return sum(a*x[i] for i, a in self.terms)

    def scatter(self, x, scalar):
        for i, a in self.terms:
            x[i] += scalar*a


def problem(stiffness=100., push=.65):
    """Mass-normalized vertical and rotational speeds of eight plates."""
    u, contacts = [], []
    for j in range(8):
        i = 2*j
        u.extend((-.15-.06*(j % 3), .03*(-1)**j))
        # A local support below each plate, evaluated off-center.
        contacts.append(Row(stiffness*(1+j), .02,
                            ((i, 1.), (i+1, .75*(-1)**j))))
        if j:
            # Closing speed between upper and lower plate points.
            contacts.append(Row(.08*stiffness, .025,
                                ((i, 1.), (i+1, -.6), (i-2, -1.), (i-1, .4))))
    u[-2] -= push
    return u, contacts


def evaluate(x, u, rows):
    gradient = add(x, u, -1.)
    value = .5*dot(gradient, gradient)
    active = []
    for row in rows:
        speed = row.apply(x)+row.gap
        if speed < 0:
            value += .5*row.weight*speed*speed
            row.scatter(gradient, row.weight*speed)
            active.append(row)
    return value, gradient, active


def hessian(rows, v):
    out = v.copy()
    for row in rows:
        row.scatter(out, row.weight*row.apply(v))
    return out


def precondition(rows, n, mode):
    """Use each plate's principal 2x2 block. Omit inter-plate couplings only here."""
    if mode == "identity":
        return lambda v: v.copy()
    if mode not in ("diagonal", "block"):
        raise ValueError("Unknown preconditioner")
    diag, off = [1.]*n, [0.]*(n//2)
    for row in rows:
        for i, a in row.terms:
            diag[i] += row.weight*a*a
            if mode == "block" and i % 2 == 0:
                off[i//2] += row.weight*a*dict(row.terms).get(i+1, 0.)

    def solve(v):
        out = []
        for i in range(0, n, 2):
            a, b, c = diag[i], off[i//2], diag[i+1]
            det = a*c-b*b
            out.extend(((c*v[i]-b*v[i+1])/det, (a*v[i+1]-b*v[i])/det))
        return out
    return solve


def pcg(rows, rhs, mode="block", rtol=1.e-11):
    """Preconditioned conjugate gradients for the SPD active Hessian."""
    n = len(rhs)
    apply = precondition(rows, n, mode)
    x = [0.]*n
    r = rhs.copy()
    if not norm(r):
        return x, 0
    p = apply(r)
    rz = dot(r, p)
    for k in range(1, 5*n+1):
        hp = hessian(rows, p)
        step = rz/dot(p, hp)
        x = add(x, p, step)
        r = add(r, hp, -step)
        if norm(r) <= rtol*norm(rhs):
            return x, k
        z = apply(r)
        new = dot(r, z)
        p = add(z, p, new/rz)
        rz = new
    raise ValueError("PCG did not reach its relative residual tolerance")


def solve(u, contacts, mode="block"):
    x = u.copy()
    work = 0
    for outer in range(20):
        value, g, active = evaluate(x, u, contacts)
        if norm(g) < 1.e-9:
            return x, active, outer, work
        direction, steps = pcg(active, [-v for v in g], mode)
        work += steps
        alpha = 1.
        while alpha >= 2.**-20:
            trial = add(x, direction, alpha)
            if evaluate(trial, u, contacts)[0] <= value+1.e-4*alpha*dot(g, direction):
                x = trial
                break
            alpha *= .5
        else:
            raise ValueError("Line search rejected all steps")
    raise ValueError("Newton solve exceeded its iteration budget")


def configure(parser):
    parser.add_argument("--stiffness", type=float, default=100., help="Contact penalty from 1 to 1000")


def run(args):
    if not 1 <= args.stiffness <= 1000:
        raise ValueError("Choose stiffness from 1 to 1000")
    u, contacts = problem(args.stiffness)
    previous = None
    for mode in ("identity", "diagonal", "block"):
        x, active, outer, work = solve(u, contacts, mode)
        residual = norm(evaluate(x, u, contacts)[1])
        if previous is not None and norm(add(x, previous, -1.)) > 1.e-8:
            raise ValueError("Preconditioners led to inconsistent roots")
        print(f"{mode:8}   Newton {outer}   PCG {work:2}   active {len(active)}   residual {residual:.1e}")
        previous = x
