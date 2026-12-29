"""Regenerate V140 search, safety decisions and steering using recorded sensors and the frozen policy."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab.score_replay import jobs as batches
from descent_lab.score_replay import total
from fidelity_lab.native import Verifier
from focus_lab.score_replay import recordings
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.score import sources

from . import robot
from .score_protocol import DESIGN, FAMILIES, TEST, verify_schedule


def jobs_for(root, block=None, split=None, case=None, mode=None):
    """A finished split can be inspected together, including a short development run."""
    if block is None or case is not None:
        return list(batches(root, block, split, case, mode, bench=robot, schedule=verify_schedule))
    families, allowed, generate = verify_schedule(robot, block)
    if split not in families:
        raise ValueError('A subset needs a known split')
    src = root if (root/'scan.npz').exists() else root/block/split
    if (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip() != 'OK':
        raise ValueError('Use --case for a split still in progress')
    data = read(src/'manifest.json')
    modes = tuple(data['modes'])
    if not modes or not set(modes) <= set(allowed) or len(modes) != len(set(modes)):
        raise ValueError('Unexpected control roster')
    n = len(data['recordings']) // len(modes)
    layouts = list(generate(split))
    expected = [f'{m}-{i:03d}' for i in range(n) for m in modes]
    if not 0 < n <= len(layouts) or data['recordings'] != expected or mode and mode not in modes:
        raise ValueError('Incomplete or inconsistent control panel')
    return [(src, block, split, (mode,) if mode else modes, enumerate(layouts[:n]))]


def replay(root, *, workers=1, publish=False, **selection):
    from . import planner
    root = Path(root)
    single = selection.get('block') is not None
    jobs = jobs_for(root, **selection)
    if publish and single:
        raise ValueError('Cannot publish a subset')
    path = root/'scores/replay.json'
    if not single:
        robot.independence()
        if publish and path.exists():
            raise FileExistsError(path)
        raw = read(root/'scores/sources.json')
        compare(sources(root), raw, 'raw recordings')
    models = planner.load_models(robot.MODEL)
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    try:
        parts = {job[1]+'/'+job[2]: recordings(job, planner, models, single=single) for job in jobs}
    finally:
        models[2]['engine'].close()
    counts = total(list(parts.values()))
    report = dict(total=counts, blocks=parts)
    if not single:
        for block in TEST:
            families, n, modes = DESIGN[block]
            for split in families:
                if parts[block+'/'+split]['trials'] != n*len(modes):
                    raise ValueError('Incomplete replay')
        summary = read(root/'scores/summary.json')
        expected = dict(summary['all_runs'])
        expected['aux_views'] = sum(r[kind]['refreshed']
                                    for key in ('focus', 'ablation_focus')
                                    for r in summary[key]['by_mode'].values()
                                    for kind in ('preflight', 'servo'))
        compare(counts, {k: expected[k] for k in counts}, 'replay coverage')
        compare(sources(root), raw, 'raw recordings after replay')
        if publish:
            save(path, report)
        else:
            compare(report, read(path), 'sensor replay')
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--block', choices=(*DESIGN, 'smoke'))
    parser.add_argument('--split', choices=FAMILIES)
    parser.add_argument('--case', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    print(replay(**vars(parser.parse_args())))
