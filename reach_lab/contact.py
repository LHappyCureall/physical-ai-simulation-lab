"""Planar contact access for the scanned tiles and the axis-aligned Franka paddle.

This is a geometric screen. It keeps a clear descent and a target-first
sweep, before the 3D solver predicts the actual moving bodies.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, PADDLE


LOW = np.array([.30, -.115])
HIGH = np.array([.643, .115])
SIZE = .5*np.asarray(PADDLE[:2])


def primitive(cmd):
    x, y = cmd[2:4]-cmd[:2]
    angle = abs(np.rad2deg(np.arctan2(y, x)))
    if angle >= 120.:
        return 'reverse'
    if angle >= 60.:
        return 'side'
    return 'oblique' if angle > 15. else 'forward'


def frame(state, layout):
    matrix = Rotation.from_quat(state[:, 3:]).as_matrix()
    yaw = np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.stack((c, s, -s, c), axis=-1).reshape(3, 2, 2)
    tiles = np.array([np.pad(a, ((0, 7-len(a)), (0, 0)), mode='edge') for a in layout])
    centers = state[:, None, :2]+tiles@axes
    normals = np.concatenate((np.broadcast_to(np.eye(2), axes.shape), axes), axis=1)
    half = (np.abs(normals@axes.transpose(0, 2, 1)).sum(-1)*(.5*CELL)
            +np.abs(normals)@SIZE)
    return centers, normals, half


def intervals(geometry, centers, directions):
    """Intersect the four separating-axis slabs in signed line distance.

    Returns entry and exit for each ray, body and tile. Parallel rays use
    explicit inside/outside tests so contact can start at either line end.
    """
    tiles, normals, half = geometry
    middle = np.einsum('bta,bja->btj', tiles, normals)[None] - np.einsum(
        'ra,bja->rbj', centers, normals)[:, :, None, :]
    speed = np.einsum('ra,bja->rbj', directions, normals)[:, :, None, :]
    moving = np.abs(speed) > 1.e-12
    inv = 1./np.where(moving, speed, 1.)
    center = middle*inv
    width = half[None, :, None, :]*np.abs(inv)
    location = np.where(np.abs(middle) <= half[None, :, None, :], -np.inf, np.inf)
    enter = np.where(moving, center-width, location).max(axis=-1)
    leave = np.where(moving, center+width, -location).min(axis=-1)
    return np.where(enter <= leave, enter, np.inf), leave


def screen(geometry, commands, margin=.003):
    """Reject a descent in any footprint or a direct paddle strike on a neighbor."""
    p = commands[:, :2]
    d = commands[:, 2:4]-p
    length = np.linalg.norm(d, axis=1)
    u = d/np.maximum(length[:, None], 1.e-10)
    a, b = intervals(geometry, p, u)
    contact = np.where(b[:, 0] >= 0., a[:, 0], np.inf).min(-1)
    obstacle = np.where(b[:, 1:] >= 0., a[:, 1:], np.inf).min((1, 2))
    tiles, normals, half = geometry
    delta = p[:, None, None, :]-tiles[None, :, :, :]
    gap = (np.abs(np.einsum('rbta,bja->rbtj', delta, normals))-half[None, :, None, :])
    clearance = gap.max(-1).min((1, 2))
    inside = ((commands[:, :4].reshape(-1, 2, 2) >= LOW)
              & (commands[:, :4].reshape(-1, 2, 2) <= HIGH)).all((1, 2))
    return (inside & (clearance >= margin) & (contact >= margin)
            & (contact+.001 <= length) & (obstacle > length+.001)
            & (length <= .157) & (length >= .018)
            & (commands[:, 4] >= .32) & (commands[:, 4] <= .56))


def rays(geometry, p, angle, offset, travel, *, margin=.003):
    """Anchor the stroke at first contact, independently of object yaw and shape."""
    u = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    side = np.column_stack((-u[:, 1], u[:, 0]))
    anchor = p+offset[:, None]*side
    entries, _ = intervals(geometry, anchor, u)
    t = entries[:, 0].min(axis=1)
    ok = np.isfinite(t) & (t < 0)
    hit = anchor+np.where(ok, t, 0.)[:, None]*u
    # Allow the tool to approach the rear face before driving through it.
    lead = np.full(len(t), .023)
    bound = np.min(np.where(np.abs(u) > 1.e-9,
                   (hit-np.where(u > 0, LOW, HIGH))/np.where(np.abs(u) > 1.e-9, u, 1.), np.inf), 1)
    lead = np.clip(np.minimum(lead, bound-.0002), .006, .023)
    start = hit-lead[:, None]*u
    end = hit+np.clip(travel, .003, .124)[:, None]*u
    # Keep stroke end between two 240 Hz servo ticks.
    duration = (np.floor(240*np.clip(.33+.95*(lead+travel), .35, .52))+.5)/240.
    cmd = np.column_stack((start, end, duration))
    mask = ok & screen(geometry, cmd, margin=margin)
    return cmd, mask


def proposals(state, goal, geometry, horizon):
    """Trace both direct rays and staging rays bending around nearby bodies."""
    p = state[0, :2]
    diff = goal-p
    heading = np.arctan2(diff[1], diff[0])
    dist = np.linalg.norm(diff)
    if horizon == 2:
        a = np.array([-83, -61, -44, -30, -18, -9, 0, 9, 18, 30, 44, 61, 83])
        steering = np.repeat(a, 4)
        angle = heading+np.deg2rad(steering)
        offset = np.tile([-.023, 0., .023, 0.], len(a))
        travel = dist*np.tile([.56, .57, .56, .82], len(a))
        travel *= np.clip(np.cos(np.deg2rad(steering)), .53, 1.)
    else:
        a = np.array([-60, -41, -29, -19, -11, -5, 0, 5, 11, 19, 29, 41, 60])
        steering = np.repeat(a, 7)
        angle = heading+np.deg2rad(steering)
        offset = np.tile([-.027, -.014, 0., .014, .027, -.006, .006], len(a))
        travel = dist*np.cos(np.deg2rad(steering))+np.tile([.003, .001, 0., .001, .003, -.009, .011], len(a))
    commands, valid = rays(geometry, p, angle, offset, travel)
    return commands[valid]


def away_from_neighbor(state, goal):
    j = 1+np.argmin(np.linalg.norm(state[1:, :2]-goal, axis=1))
    away = goal-state[j, :2]
    return away/max(1.e-9, np.linalg.norm(away))


def continuations(state, goal, geometry):
    p = state[0, :2]
    offset = away_from_neighbor(state, goal)*.007
    diff = goal-p+np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])[:, None]*offset
    heading = np.arctan2(diff[:, 1], diff[:, 0])
    angle = heading+np.deg2rad([0., 0., 0., -19., 19., -9., 9., 0., 0.])
    shift = np.array([-.021, 0., .021, .012, -.012, -.016, .016, 0., 0.])
    travel = np.linalg.norm(diff, axis=1)+np.array([.003, 0., .003, .001, .001, .004, .004, -.006, .002])
    cmd, mask = rays(geometry, p, angle, shift, travel)
    return cmd[mask]
