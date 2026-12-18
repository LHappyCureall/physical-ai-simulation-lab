"""Receding-horizon Panda push planner. Only camera poses enter decision making."""
import numpy as np
from itertools import product
from .protocol import yaw_quat, commands_for, path, Z
from .push import load, predict


def cases(split):
    if split not in ('dev', 'test'):
        raise ValueError(split)
    rng = np.random.default_rng(15701 if split == 'dev' else 15702)
    result = []
    for i in range(4 if split == 'dev' else 12):
        start = np.array([rng.uniform(.433, .457), rng.uniform(-.028, .028)])
        delta = np.array([rng.uniform(.121, .163), rng.uniform(-.021, .021)])
        sign = (-1)**i
        poses = np.zeros((3, 7))
        poses[0, :2] = start
        poses[1, :2] = [start[0]+rng.uniform(.144, .196), start[1]+sign*rng.uniform(.042, .093)]
        poses[2, :2] = [start[0]+rng.uniform(.145, .213), start[1]-sign*rng.uniform(.093, .120)]
        poses[:, 2] = Z+.0001
        poses[:, 3:] = yaw_quat(rng.uniform(-np.pi, np.pi, 3))
        result.append((poses, start+delta))
    return result


def tool(command, t):
    return path(np.asarray(command), t)


def load_models(path):
    return load(path) if path else None


# Limit lateral contact offsets so the pusher hits a substantial part of the target.
OPTIONS = np.array(list(product(np.linspace(-.028, .045, 9), [-.016, 0., .016],
                                [-.028, -.014, 0., .014, .028], [.34, .46])))
BEAM = 8


def plan(measured, goal, remaining, models):
    """Branch in predicted state, score terminal miss, path progress and disturbances."""
    if models is None:
        raise ValueError('A trained action model is required')
    if not np.isfinite(measured).all() or remaining < 1:
        raise ValueError('Need visible poses and positive budget')
    start = measured[0, :2]
    if np.linalg.norm(start-goal) <= .006 or goal[0] < start[0]-.003:
        return dict(commands=[], reason='within tolerance or passed reachable target')
    states = measured[None].copy()
    costs = np.zeros(1)
    history = [[]]
    explored = 0
    for level in range(remaining):
        parent = np.repeat(np.arange(len(states)), len(OPTIONS))
        opt = np.tile(OPTIONS, (len(states), 1))
        cmd = commands_for(states[parent, 0], *opt.T)
        allowed = (cmd[:, 0] >= .30) & (cmd[:, 2] <= .643) & (abs(cmd[:, [1, 3]]) <= .115).all(1)
        parent, cmd = parent[allowed], cmd[allowed]
        if not len(cmd):
            break
        next_pose = predict(states[parent], cmd, models)
        explored += len(cmd)
        aim = start+(goal-start)*(level+1)/remaining
        miss = np.linalg.norm(next_pose[:, 0, :2]-aim, axis=-1)
        disturbance = np.linalg.norm(next_pose[:, 1:, :2]-states[parent, 1:, :2], axis=-1).sum(-1)
        # Extra penalty on the final position and on off-centre strokes.
        cost = (costs[parent]+miss*(4. if level == remaining-1 else 1.)+.25*disturbance
                +.06*abs(cmd[:, 1]-states[parent, 0, 1])+.02*abs(cmd[:, 3]-cmd[:, 1]))
        ids = np.argsort(cost, kind='stable')[:BEAM]
        history = [history[parent[i]]+[dict(command=cmd[i].tolist(), predicted=next_pose[i].tolist())]
                   for i in ids]
        states, costs = next_pose[ids], cost[ids]
    return dict(commands=[x['command'] for x in history[0]], predicted=[x['predicted'] for x in history[0]],
                cost_m=float(costs[0]), evaluated=explored)
