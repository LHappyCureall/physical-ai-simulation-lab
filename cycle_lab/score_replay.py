"""Rebuild every V72 command from RGB-D and hand impulses, independently of scoring."""
from argparse import ArgumentParser
from pathlib import Path

from continual_lab.score_replay import _recordings
from fidelity_lab.native import Verifier
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.score import sources
from . import robot
from .score_protocol import DESIGN, FAMILIES, TEST, verify_schedule


def jobs(root, block=None, split=None, case=None, mode=None, *, bench=robot, schedule=verify_schedule):
    """Support inspecting one finished JSON/NPZ pair during an ongoing split."""
    if block is None:
        if any(x is not None for x in (split, case, mode)):
            raise ValueError('Single case inspection requires --block --split --case')
        for name in TEST:
            families, modes, source = schedule(bench, name)
            for level in families:
                yield root/name/level, name, level, modes, enumerate(source(level))
        return
    if split is None or case is None:
        raise ValueError('Choose both a split and a case')
    families, modes, source = schedule(bench, block)
    if split not in families:
        raise ValueError(f'No {split} family in {block}')
    layouts = list(source(split))
    if not 0 <= case < len(layouts) or (mode is not None and mode not in modes):
        raise ValueError('Invalid layout or control mode')
    folder = root if (root/'scan.npz').exists() else root/block/split
    yield folder, block, split, (mode,) if mode else modes, [(case, layouts[case])]


def replay(root, *, publish=False, workers=3, bench=robot, design=DESIGN, controller=None,
           get_jobs=jobs, **selection):
    root = Path(root)
    groups = list(get_jobs(root, **selection))
    single = selection.get('block') is not None
    target = root/'scores/replay.json'
    if single and publish:
        raise ValueError('Cannot publish a subset')
    if not single:
        bench.independence()
        if publish and target.exists():
            raise FileExistsError(target)
        prior = read(root/'scores/sources.json')
        compare(sources(root), prior, 'recordings')
    if controller is None:
        from . import planner as controller
    models = controller.load_models(bench.MODEL)
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    results = {}
    try:
        for job in groups:
            block, split = job[1:3]
            results[f'{block}/{split}'] = _recordings(job, controller, models, inspect=single)
    finally:
        models[2]['engine'].close()
    totals = {k: sum(r[k] for r in results.values())
              for k in ('trials', 'decisions', 'strokes', 'physics_ticks', 'servo_updates')}
    record = dict(total=totals, blocks=results)
    if not single:
        for name in TEST:
            families, n, modes = design[name]
            for s in families:
                if results[f'{name}/{s}']['trials'] != n*len(modes):
                    raise ValueError(f'Incomplete replay for {name}/{s}')
        compare(sources(root), prior, 'recordings after replay')
        info = read(root/'scores/summary.json')['all_runs']
        expected = dict(trials=info['trials'], decisions=info['all_calls']['decisions'],
                        strokes=info['strokes'], physics_ticks=info['physics_ticks'],
                        servo_updates=info['servo']['frames'])
        compare(totals, expected, 'coverage')
        if publish:
            save(target, record)
        else:
            compare(record, read(target), 'replay')
    return record


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--block', choices=DESIGN)
    parser.add_argument('--split', choices=FAMILIES)
    parser.add_argument('--case', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    print(replay(**vars(parser.parse_args())))
