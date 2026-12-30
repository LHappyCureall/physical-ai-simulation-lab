"""Fail closed unless independent, intact outcomes meet all registered gates."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from .records import sources
from . import robot,criteria
from .freeze import snapshot


def decision(root):
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'controller')
    base = root/'scores'
    compare(sources(root),read(base/'sources.json'),'qualification, paired and control captures')
    report = read(base/'summary.json')
    counts = read(base/'replay.json')['total']
    if counts['trials']!=324:
        raise ValueError('Incomplete replay')
    t = read(root/'rollout.json')['targets']
    evidence = read(robot.ROOT/'returns/fit.json')
    for key,sha in evidence['files'].items():
        if digest(robot.ROOT/'forks'/key)!=sha:
            raise ValueError('Altered branch replay')
    exact = len({r['hash'] for r in evidence['rows'] if r['eligible']})
    twins = report['ablate']['repeat']['physical']
    result = criteria.review(report['gate'],report['paired'],exact,t['four_step_windows'],
                             t['upper_ci95_deg'],twins)
    files = ['scores/'+name+'.json' for name in ('gate','paired','ablate','sources','summary','replay','sensing','tails','twins')]
    return dict(**result,exact_layouts=exact,closed_loop_matches=twins,counts=counts,
                inputs={k:digest(root/k) for k in files+['rollout.json','uncertainty.json']} |
                       {k:digest(robot.ROOT/k) for k in ('returns/fit.json','freeze.json')})


def check(root,publish=False):
    result = decision(root)
    receipt = root/'promotion.json'
    if publish:
        if receipt.exists():
            raise FileExistsError(receipt)
        save(receipt,result)
    else:
        compare(result,read(receipt),'promotion decision')
    print(result['checks'],result['default'])
    return result['default']


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    check(**vars(cli.parse_args()))
