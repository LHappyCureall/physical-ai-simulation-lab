"""Build paired one- and two-action forecasts from prior RGB-D executions."""
from pathlib import Path

import numpy as np

from constrained_lab.planner import update
from coupled_lab.planner import _points
from fidelity_lab.native import Verifier
from fidelity_lab.robot import FINAL, MODES, MORE, V22_WEIGHTS
from object_lab.observations import digest
from pose_lab.audit import read
from spatial_lab.model import load
from unified_lab.arm_score import _scan


ARCHIVE = Path(__file__).resolve().parents[1]/'reference/fidelity'
NATIVE = ARCHIVE/'model/weights.npz'
SETS = (('robot', MODES), ('followup', MORE), ('refit', FINAL))


def split(level, case):
    if level not in ('low', 'high') or case not in range(6):
        raise ValueError('Unknown material level or case')
    if case < 4:
        return 'train'
    return 'validation' if case == (4 if level == 'low' else 5) else 'test'


def paired(engine, geometry, encoder, observed, commands, impulses):
    """Both planned actions are fixed. Only the one-step branch re-senses."""
    history = [(observed[0], commands[0], observed[1], impulses[0])]
    initial = _points(*update(history, geometry, encoder))[:1]
    sequence, a = engine.predict(observed[1], commands[None, 1:], geometry, initial)
    history.append((observed[1], commands[1], observed[2], impulses[1]))
    updated = _points(*update(history, geometry, encoder))[:1]
    last, b = engine.predict(observed[2], commands[None, 2:], geometry, updated)
    info = dict(ticks=a['ticks']+b['ticks'], unconverged=a['unconverged']+b['unconverged'],
                peak_residual=max(a['peak_residual'], b['peak_residual']))
    return np.concatenate((sequence[0, 0], last[0, 0])), info


def records(label):
    """Training reads visual poses, executed commands and completed hand impulses."""
    if label not in ('train', 'validation', 'test'):
        raise ValueError(label)
    sources = read(ARCHIVE/'sources.json')
    used = {'encoder': digest(V22_WEIGHTS), 'native': digest(NATIVE)}
    if used['native'] != sources['model/weights.npz']:
        raise ValueError('Changed V33 weights')

    def check(path):
        key = path.relative_to(ARCHIVE).as_posix()
        used[key] = digest(path)
        if used[key] != sources[key]:
            raise ValueError(f'Changed episode {key}')

    encoder = load(V22_WEIGHTS)
    engine = Verifier(NATIVE, workers=1)
    data, groups, counts = [], [], []
    try:
        for cohort, modes in SETS:
            for level in ('low', 'high'):
                folder = ARCHIVE/cohort/level
                scan = folder/'scan.npz'
                check(scan)
                _, _, geometry = _scan(scan, sources[scan.relative_to(ARCHIVE).as_posix()])
                for case in range(6):
                    if split(level, case) != label:
                        continue
                    groups.append(f'{cohort}/{level}/{case}')
                    for mode in modes:
                        src = folder/f'{mode}-{case:03d}.npz'
                        check(src)
                        with np.load(src, allow_pickle=False) as z:
                            obs, cmd = z['observed'], z['actions']
                            goal, ticks, paddle = z['goal'], z['ticks'], z['paddle']
                            if (obs.shape != (4, 3, 7) or cmd.shape != (3, 5) or ticks.shape != (4,)
                                    or ticks[0] != 0 or ticks[-1] != len(paddle) or (np.diff(ticks) <= 0).any()
                                    or not all(np.isfinite(x).all() for x in (obs, cmd, goal, paddle))):
                                raise ValueError(f'Expected three fully recorded pushes in {src.name}')
                            impulses = [float(paddle[a:b].sum(dtype=np.float64))
                                        for a, b in zip(ticks[:-1], ticks[1:])]
                            raw, info = paired(engine, geometry, encoder, obs, cmd, impulses)
                            # Endpoint truth is only for reporting after the pairing.
                            truth = z['state'][ticks[2:], :, :7] if label == 'test' else obs[2:]
                        data.append((obs, cmd[1:], goal, raw, truth))
                        counts.append(info)
    finally:
        engine.close()
    meta = dict(groups=groups, episodes=len(data), sources=used,
                ticks=sum(c['ticks'] for c in counts),
                unconverged=sum(c['unconverged'] for c in counts),
                peak_residual=max(c['peak_residual'] for c in counts))
    return tuple(map(np.stack, zip(*data))), meta
