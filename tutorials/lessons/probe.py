"""Identify mass and friction from a push"""
import math
import random

G = 9.81
PULSE = .05
FORCE = 5.


def distance(t, mass, mu, force):
    """Closed-form Coulomb slider, clamped at rest."""
    b = G*mu
    accel = max(0., force/mass-b)
    on = min(t, PULSE)
    coast = min(max(t-PULSE, 0.), accel*PULSE/b)
    return .5*accel*on*on+accel*on*coast-.5*b*coast*coast


def identify(times, samples):
    """Fit a=F/m and b=mu*g on the moving branch from position samples."""
    if len(times) != len(samples) or len(times) < 2 or min(times) <= 0:
        raise ValueError("Supply matched samples at known positive times")
    aa = ab = bb = ay = by = 0.
    for t, y in zip(times, samples):
        on = min(t, PULSE)
        u, v = on*(t-.5*on), -.5*t*t
        aa, ab, bb = aa+u*u, ab+u*v, bb+v*v
        ay, by = ay+u*y, by+v*y
    det = aa*bb-ab*ab
    if det <= 1.e-12*aa*bb:
        raise ValueError("Pulse-only data cannot separate mass and friction")
    a, b = (bb*ay-ab*by)/det, (aa*by-ab*ay)/det
    if b <= 0 or (a-b)*PULSE <= b*(max(times)-PULSE):
        raise ValueError("This fit requires sliding throughout the observation window")
    return FORCE/a, b/G


def command(goal, mass, mu):
    b = mu*G
    return .5*mass*(b+math.sqrt(b*b+8*b*goal/PULSE**2))


def configure(parser):
    parser.add_argument("--noise-mm", type=float, default=.5, help="Sensor noise standard deviation (0 to 2)")


def run(args):
    if not 0 <= args.noise_mm <= 2:
        raise ValueError("Use noise between 0 and 2 mm")
    true = (.25, .20)
    rng = random.Random(310)
    times = [k/60 for k in range(1, 19)]
    samples = [distance(t, *true, FORCE)+rng.gauss(0., args.noise_mm*.001) for t in times]
    mass, mu = identify(times, samples)
    goal = .35
    force = command(goal, mass, mu)
    reached = distance(3., *true, force)
    if abs(distance(3., mass, mu, force)-goal) > 1.e-10:
        raise ValueError("Inverse and forward models disagree")
    print(f"Estimated mass {mass:.4f} kg   friction {mu:.4f}")
    print(f"Command {force:.3f} N   signed error {1000*(reached-goal):+.2f} mm")
