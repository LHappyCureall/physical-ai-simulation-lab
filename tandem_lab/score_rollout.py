"""Reconstruct causal V95 and V98 forecasts on the same issued action sequence."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab.score_protocol import orientation_targets
from lateral_lab import score_rollout as lateral, spin as v95
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from refine_lab.score import sources
from unified_lab.arm_score import _scan
from . import robot, spin
from .score_protocol import (DESIGN, TEST, compare_live, reference_uncertainty,
                             stability, verify_cases)


def setup():
    return lateral.setup(bench=robot,model=spin,reference=v95)


def analyze(root,block,mode,study,cache,layouts):
    result = lateral.analyze(root,block,mode,study,cache,layouts,compare_live=compare_live)
    result['uncertainty_reference'] = reference_uncertainty(result['cases'])
    return result


def audit(root,publish=False,*,bench=robot,design=DESIGN,verify=verify_cases,initialize=setup,
          parent='v95',measure=analyze,orientation=orientation_targets):
    root = Path(root)
    target = root/'rollout.json'
    if publish and target.exists():
        raise FileExistsError(target)
    archive = read(root/'scores/sources.json')
    compare(sources(root),archive,'Recordings')
    result = dict(weights=digest(bench.WORLD),**{parent:digest(bench.FROZEN)},
                  guide=digest(bench.TERMINAL),bootstrap=BOOTSTRAP,seed=SEED)
    cache = initialize()
    try:
        layouts = {}
        for block in TEST:
            study = read(root/'scores'/f'{block}.json')
            verify(study,block)
            families,_,modes = design[block]
            for s in families:
                folder = root/block/s
                meta = read(folder/'manifest.json')
                if meta['world_sha256']!=result['weights'] or meta['frozen_sha256']!=result[parent]:
                    raise ValueError('Wrong model or parent checkpoint')
                layouts[block,s] = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            result[block] = {m:measure(root,block,m,study,cache,layouts) for m in modes if m!='v46'}
    finally:
        cache['engine'].close()
    primary = result['paired']['full']
    compare(primary['all']['4'],primary['four_steps']['4'],'Four-step population')
    result['targets'] = orientation(primary['all']['4'])
    compare(sources(root),archive,'Recordings after forecast')
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'Forecasts')
    print(result['targets'],stability(primary))
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
