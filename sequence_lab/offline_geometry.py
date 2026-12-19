"""V37 geometric control. Check for nonoverlapping static endpoints on the table."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.geometry import CELL
from reach_lab.residual import yaw
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from .offline import LIMIT, ROOT, TARGET


KINDS = ('fixed', 'turn', 'shift', 'both')
MARGIN = .0005
POWER = 12


def clearance(xy, angle, layout):
    """Minimum SAT gap for every pair of tiles belonging to different bodies.

    Each tile is a yawed square of side CELL. Its projection and that of
    the opposing square sum to the same half-width along all four normals.
    Positive gap means a separating axis exists. This is not Euclidean distance.
    """
    c, s = np.cos(angle), np.sin(angle)
    axes = np.stack((c, s, -s, c), axis=-1).reshape(-1, 3, 2, 2)
    cells = [xy[:, j, None]+layout[j]@axes[:, j] for j in range(3)]
    smallest = np.full(len(xy), np.inf)
    for a, b in combinations(range(3), 2):
        delta = cells[a][:, :, None]-cells[b][:, None]
        normals = np.concatenate((axes[:, a], axes[:, b]), axis=1)
        abs_dot = np.abs(axes[:, a, :1]@axes[:, b].transpose(0, 2, 1))
        extent = .5*CELL*(1.+abs_dot[:, 0].sum(-1))
        projection = np.abs(np.einsum('ntka,nja->ntkj', delta, normals))
        smallest = np.minimum(smallest, projection.max(-1).min((1, 2))-extent)
    return smallest


def _disk(r, angle):
    return np.sqrt(r)[:, None]*np.column_stack((np.cos(angle), np.sin(angle)))


def sample(reset, layout, goal):
    """Factorial comparison, reusing exactly the same target poses across conditions."""
    points = qmc.Sobol(6, scramble=False).random_base2(POWER).T
    near = 1+int(np.argmin(np.linalg.norm(reset[1:, :2]-goal, axis=1)))
    result = dict(near=near)
    for kind in KINDS:
        xy = np.repeat(reset[None, :, :2], len(points[0]), axis=0)
        angles = np.repeat(yaw(reset)[None], len(xy), axis=0)
        xy[:, 0] = goal+TARGET*_disk(points[0], 2*np.pi*points[1])
        angles[:, 0] += 2*np.pi*points[2]
        if kind in ('turn', 'both'):
            angles[:, near] += 2*np.pi*points[3]
        if kind in ('shift', 'both'):
            xy[:, near] += LIMIT*_disk(points[4], 2*np.pi*points[5])
        gap = clearance(xy, angles, layout)
        i = gap.argmax()
        result[kind] = dict(hits=int((gap >= MARGIN).sum()), best_gap_mm=float(1000*gap[i]),
                            best_xy_m=xy[i].tolist(), best_yaw_rad=angles[i].tolist())
    return result


def evaluate(folder):
    search = read(folder/'search.json')
    if search['sources']['sources.json'] != digest(ROOT/'sources.json'):
        raise ValueError('Changed V36 sources')
    sources = read(ROOT/'sources.json')
    rows = []
    for study in ('robot', 'confirm'):
        for split in ('low', 'high'):
            src = ROOT/study/split
            K, T, layout = _scan(src/'scan.npz', sources[f'{study}/{split}/scan.npz'])
            for index in range(6):
                key = f'{study}/{split}/full-{index:03d}.npz'
                if digest(ROOT/key) != sources[key]:
                    raise ValueError(f'Changed reset {key}')
                with np.load(ROOT/key, allow_pickle=False) as z:
                    reset = estimate(z['rgb'][0], z['depth'][0], K, T, layout, tabletop=True)
                    metrics = sample(reset, layout, z['goal'])
                case, = [r for r in search['cases'] if (r['study'], r['split'], r['index'])
                         == (study, split, index)]
                rows.append(dict(study=study, split=split, index=index,
                                 dynamic_hit=bool(case['post_probe']['expanded']['nominal']), **metrics))
    def stats(trials):
        return dict(layouts=len(trials), **{k: sum(r[k]['hits'] > 0 for r in trials) for k in KINDS},
                    any=sum(any(r[k]['hits'] for k in KINDS) for r in trials))

    return dict(search_sha256=digest(folder/'search.json'), samples_per_condition=2**POWER,
                clearance_mm=1000*MARGIN, all=stats(rows),
                no_dynamic_hit=stats([r for r in rows if not r['dynamic_hit']]), cases=rows)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    file = args.folder/'geometry.json'
    if args.publish:
        if file.exists():
            raise FileExistsError(file)
        save(file, evaluate(args.folder))
    else:
        compare(evaluate(args.folder), read(file), 'geometry')
        print('Verified static goal-fit search')
