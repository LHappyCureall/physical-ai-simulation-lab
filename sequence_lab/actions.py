"""Contact-first strokes for a selected piece, in world coordinates (metres)."""
import numpy as np

from reach_lab import contact


def focus(geometry, body):
    """Only permute the geometric test. Physics and material indices never change."""
    if body not in (0, 1, 2):
        raise ValueError('Unknown body')
    order = [body]+[i for i in range(3) if i != body]
    return tuple(x[order] for x in geometry)


def obstacle(state, geometry, goal):
    """Short eccentric strokes to create space without exhausting the drift allowance."""
    j = 1+int(np.argmin(np.linalg.norm(state[1:, :2]-goal, axis=1)))
    toward = state[j, :2]-goal
    angle = np.arctan2(toward[1], toward[0])
    directions = angle+np.deg2rad(np.repeat([0, -38, 38, -76, 76], 6))
    offsets = np.tile([-.034, -.018, 0., .018, .034, 0.], 5)
    stroke = np.tile([.016, .013, .015, .013, .016, .009], 5)
    commands, ok = contact.rays(focus(geometry, j), state[j, :2], directions, offsets, stroke)
    return commands[ok], j


def finish(state, goal, geometry, *, compact=False):
    """Aim on the safer half of the goal disk. Try both senses of rotation."""
    p = state[0, :2]
    away = contact.away_from_neighbor(state, goal)
    delta = goal-p+.006*away
    heading, distance = np.arctan2(delta[1], delta[0]), np.linalg.norm(delta)
    if compact:
        turn = np.array([0, 0, 0, -14, 14, -26, 26, -7, 7, 0, 0, 0])
        offset = np.array([0, -23, 23, 14, -14, -12, 12, -6, 6, -12, 12, 0])*.001
        extra = np.array([0, 4, 4, 1, 1, 2, 2, -4, -4, 2, 2, -8])*.001
    else:
        turn = np.repeat([-56, -39, -26, -16, -9, -4, 0, 4, 9, 16, 26, 39, 56], 8)
        offset = np.tile([-29, -17, -8, 0, 8, 17, 29, 0], 13)*.001
        extra = np.tile([5, 3, 1, 0, 1, 3, 5, -9], 13)*.001
    u = np.deg2rad(turn)
    rays, valid = contact.rays(geometry, p, heading+u, offset, distance*np.cos(u)+extra)
    return rays[valid]


def refine(commands, poses, goal, geometry, away):
    # A local inverse-translation step only generates candidates. Every extra
    # stroke goes back through the geometry screen and rigid body solver.
    q = np.repeat(commands, 6, 0)
    error = goal-poses[:, 0, :2]
    shift = np.clip(error[:, None]+away*np.array([.0, .005, .008, .005, .005, .007])[:, None], -.024, .024)
    delta = commands[:, 2:4]-commands[:, :2]
    n = np.column_stack((-delta[:, 1], delta[:, 0]))/np.maximum(1.e-9, np.linalg.norm(delta, axis=1)[:, None])
    q[:, 2:4] += shift.reshape(-1, 2)
    q[:, :2] += (n[:, None]*np.array([0, 0, 0, -.005, .005, .0])[:, None]).reshape(-1, 2)
    q[5::6, 2:4] -= .05*delta
    return q[contact.screen(geometry, q)]
