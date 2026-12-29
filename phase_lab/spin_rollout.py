"""V140. Open-loop comparison at identical recorded commands for V135 and V139."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from pivot_lab import spin as v135
from lateral_lab import score_rollout as replay
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from refine_lab.score import sources
from unified_lab.arm_score import _scan
from . import robot, spin
from .score_protocol import (DESIGN, TEST, compare_live, rotation_targets,
                             stability, reference_uncertainty, verify_cases)


def setup():
    bench = SimpleNamespace(WORLD=robot.SPIN,FROZEN=robot.SPIN135,
                            POLICY=robot.POLICY,TERMINAL=robot.TERMINAL)
    cache = replay.setup(bench=bench,model=spin,reference=v135)
    cache.update(history_from=spin.history_from,reference_history=True)
    return cache


def analyze(root,block,mode,study,cache,layouts):
    result = replay.analyze(root,block,mode,study,cache,layouts,compare_live=compare_live)
    result['uncertainty_reference'] = reference_uncertainty(result['cases'])
    return result


def audit(root,publish=False):
    root = Path(root)
    path = root/'rollout.json'
    if publish and path.exists():
        raise FileExistsError(path)
    originals = read(root/'scores/sources.json')
    compare(sources(root),originals,'V140 recordings')
    result = dict(weights=digest(robot.SPIN),v135=digest(robot.SPIN135),
                  guide=digest(robot.TERMINAL),bootstrap=BOOTSTRAP,seed=SEED)
    cache = setup()
    try:
        layouts = {}
        for block in TEST:
            study = read(root/'scores'/f'{block}.json')
            verify_cases(study,block)
            families,_,modes = DESIGN[block]
            for split in families:
                folder = root/block/split
                meta = read(folder/'manifest.json')
                if (meta['spin_sha256']!=result['weights'] or
                        meta['spin135_sha256']!=result['v135']):
                    raise ValueError('Wrong model or parent checkpoint')
                layouts[block,split] = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            result[block] = {m:analyze(root,block,m,study,cache,layouts) for m in modes}
            print(block,{m:result[block][m]['online_estimates'] for m in modes},flush=True)
    finally:
        cache['engine'].close()
    primary = result['paired']['full']
    compare(primary['all']['4'],primary['four_steps']['4'],'Four-step population')
    result['targets'] = rotation_targets(primary['all']['4'])
    compare(sources(root),originals,'V140 recordings after forecast')
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V139 matched forecasts')
    print(result['targets'],stability(primary))
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
