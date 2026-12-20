"""Plan and replan a Franka push"""
import math
from .rgbd import unproject

# Millimetres. The target moves in XY. The obstacle can slide only along Y.
RESET = (0., 0., 9.)
GOAL = (100., 0.)
ACTIONS = {"clear": (0., 0., 16.), "up": (0., 26., 0.), "down": (0., -26., 0.)}
ACTIONS.update({f"x{d}": (d, 0., 0.) for d in (40, 30, 20, 10)})
BUDGET = 5


def observe(state):
    """Overhead pinhole with 1 mm per pixel, no other sensor error."""
    x, y, neighbor = state
    def locate(a, b):
        return unproject(round(160+a), round(120+b), 500., 500., 160., 120.)[:2]
    return (*locate(x, y), locate(55., neighbor)[1])


def clearance(a, b):
    """Minimize squared relative distance over the entire straight stroke."""
    dx, dy = a[0]-55., a[1]-a[2]
    vx, vy = b[0]-55.-dx, b[1]-b[2]-dy
    t = min(1., max(0., -(dx*vx+dy*vy)/max(1.e-12, vx*vx+vy*vy)))
    return math.hypot(dx+t*vx, dy+t*vy)


def advance(state, action, gain):
    trial = tuple(a+gain*d for a, d in zip(state, ACTIONS[action]))
    if (not 0 <= trial[0] <= 115 or abs(trial[1]) > 32 or abs(trial[2]-RESET[2]) > 20
            or clearance(state, trial) < 20):
        return None
    return trial


def plan(state, gain, remaining, locked):
    """Enumerate up to four strokes. Include the option to stop after any prefix."""
    best = (math.dist(state[:2], GOAL), ())

    def search(node, sequence):
        nonlocal best
        if len(sequence) == min(4, remaining):
            return
        for action in ACTIONS:
            if action == "clear" and (locked or node[2] > RESET[2]):
                continue
            trial = advance(node, action, gain)
            if trial is None:
                continue
            path = sequence+(action,)
            cost = math.dist(trial[:2], GOAL)+.4*len(path)+.05*abs(trial[2]-state[2])
            best = min(best, (cost, path))
            search(trial, path)
    search(state, ())
    return best[1]


def execute(actual_gain, feedback, locked=False):
    state, model_gain = RESET, 1.
    queue = plan(observe(state), model_gain, BUDGET, locked)
    moves, peak, blocked = [], 0., False
    while queue and len(moves) < BUDGET:
        before = observe(state)
        action, queue = queue[0], queue[1:]
        trial = advance(state, action, actual_gain)
        if trial is None:
            blocked = True
            break
        state = trial
        moves.append(action)
        peak = max(peak, abs(state[2]-RESET[2]))
        if feedback:
            seen = observe(state)
            model_gain = math.dist(seen, before)/math.hypot(*ACTIONS[action])
            queue = plan(seen, model_gain, BUDGET-len(moves), locked)
    error = math.dist(state[:2], GOAL)
    return moves, error, peak, not blocked and error <= 10 and peak <= 20


def configure(parser):
    parser.add_argument("--gain", type=float, default=.8, help="Actual travel per commanded mm, 0.65 to 1")
    parser.add_argument("--locked", action="store_true", help="Forbid moving the obstacle")


def run(args):
    if not .65 <= args.gain <= 1.:
        raise ValueError("Choose gain from 0.65 to 1")
    for name, feedback in (("Plan once", False), ("Replan", True)):
        moves, error, peak, passed = execute(args.gain, feedback, args.locked)
        print(f"{name:9}   {','.join(moves)}   error {error:.1f} mm   drift {peak:.1f} mm   pass {passed}")
