"""Predict collisions and rotation"""
import math
from dataclasses import dataclass


@dataclass
class Body:
    mass: float
    inertia: float
    y: float
    speed: float
    spin: float = 0.


def contact(a, b, height, restitution):
    """Instantaneous x-normal pair impact at a shared world y coordinate."""
    ra, rb = height-a.y, height-b.y
    closing = (a.speed-ra*a.spin)-(b.speed-rb*b.spin)
    mobility = 1/a.mass+1/b.mass+ra*ra/a.inertia+rb*rb/b.inertia
    impulse = (1+restitution)*max(0., closing)/mobility
    for body, lever, j in ((a, ra, -impulse), (b, rb, impulse)):
        body.speed += j/body.mass
        body.spin -= lever*j/body.inertia
    return impulse


def invariants(bodies):
    p = sum(b.mass*b.speed for b in bodies)
    angular = sum(b.inertia*b.spin-b.y*b.mass*b.speed for b in bodies)
    energy = sum(.5*(b.mass*b.speed**2+b.inertia*b.spin**2) for b in bodies)
    return p, angular, energy


def chain(height, inertia_scale):
    bodies = [Body(m, inertia_scale*m*.001, 0., v)
              for m, v in ((.24, .8), (.2, 0.), (.3, 0.))]
    start = invariants(bodies)
    impulses = [contact(bodies[i], bodies[i+1], h, .35)
                for i, h in enumerate((height, -.5*height))]
    end = invariants(bodies)
    if max(abs(end[i]-start[i]) for i in (0, 1)) > 1.e-12 or end[2] > start[2]+1.e-12:
        raise ValueError("Impulse balance or dissipation failed")
    return bodies, impulses, start[2]-end[2]


def configure(parser):
    parser.add_argument("--arm-mm", type=float, default=18., help="First signed lever arm")


def run(args):
    if abs(args.arm_mm) > 25:
        raise ValueError("Keep the lever arm within 25 mm of the center")
    bodies, impulses, loss = chain(.001*args.arm_mm, 1.)
    biased = chain(.001*args.arm_mm, 1.05)[0]
    rate_error = biased[1].spin-bodies[1].spin
    # The two events are prescribed. Coast after the second impact.
    errors = [math.degrees(abs(math.remainder(rate_error*t, 2*math.pi))) for t in (.1, 1.)]
    print(f"Impulses {impulses[0]:.4f}, {impulses[1]:.4f} N s   dissipated {loss:.4f} J")
    print(f"Middle spin {bodies[1].spin:.3f} rad/s   yaw errors {errors[0]:.2f}, {errors[1]:.2f} deg")
