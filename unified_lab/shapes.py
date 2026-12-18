"""Split by geometry up to all rotations and reflections of a square grid."""
from functools import lru_cache
import numpy as np
from pose_lab.geometry import CELL, body as build


def normal(points):
    x = min(i for i, _ in points)
    y = min(j for _, j in points)
    return tuple(sorted((i-x, j-y) for i,j in points))


def orbit(points):
    return {normal([(a*i,b*j) for i,j in g]) for g in (points, [(j,i) for i,j in points])
            for a in (-1,1) for b in (-1,1)}


@lru_cache(None)
def catalog():
    group = {((0,0),)}
    result = []
    for n in range(2,8):
        more = set()
        for g in group:
            for x,y in g:
                for p in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if p in g:
                        continue
                    k = min(orbit(g+(p,)))
                    if max(max(z) for z in k) < 4:
                        more.add(k)
        group = more
        if n >= 5:
            for g in sorted(group):
                a = np.array(g)
                # Avoid ambiguous flips and initial overlap with the pusher.
                if len(orbit(g)) == 8 and np.linalg.norm(a-a.mean(0),axis=1).max() < 2.12:
                    result.append(g)
    return tuple(result)


def body(stage, path, index, position, quat, layout, visual=True):
    return build(stage, path, index, position, quat, visual, layout=layout)


def offsets(g):
    a = np.asarray(g)
    return (a-a.mean(0))*CELL

# Separate three-shape validation, primary and extra long-horizon cohorts.
DEV = (11, 3, 39)
TEST = (9, 4, 36)
LONG = (16, 1, 33)


def cells(split):
    ids = {'val': DEV, 'armval': DEV, 'armdev': DEV, 'test': TEST, 'armtest': TEST,
           'long': LONG, 'spincheck': LONG}[split]
    return tuple(offsets(catalog()[i]) for i in ids)


@lru_cache(None)
def indices(split):
    ids = sorted(set(range(len(catalog())))-set(DEV+TEST+LONG))
    rng = np.random.default_rng({'train': 16601, 'armtrain': 16602}[split])
    return np.array([rng.choice(ids, 3, replace=False) for _ in range(2304 if split=='train' else 9216)])


def layouts(split, start, stop):
    if split in ('train','armtrain'):
        table = tuple(map(offsets, catalog()))
        return [tuple(table[i] for i in row) for row in indices(split)[start:stop]]
    return [cells(split)]*(stop-start)
