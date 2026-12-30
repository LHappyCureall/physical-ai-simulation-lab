"""Fail closed unless independent, intact outcomes meet all registered gates."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from refine_lab.score import sources
from . import robot,criteria
from .freeze import snapshot


def decision(root):
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'controller')
    base = root/'scores'
    compare(sources(root),read(base/'sources.json'),'paired and control captures')
    report = read(base/'summary.json')
    counts = read(base/'replay.json')['total']
    if counts['trials']!=300:
        raise ValueError('Incomplete replay')
    t = read(root/'rollout.json')['targets']
    replays = read(robot.ROOT/'prefix.json')['rows']
    exact = sum(len(row['vs_live'])==3 and all(x['exact'] for x in row['vs_live']) for row in replays)
    twins = report['ablate']['repeat']['physical']
    result = criteria.review(report['gate'],report['paired'],exact,t['four_step_windows'],
                             t['upper_ci95_deg'],twins)
    files = ['scores/'+name+'.json' for name in ('gate','paired','ablate','sources','summary','replay')]
    return dict(**result,exact_layouts=exact,closed_loop_matches=twins,counts=counts,
                inputs={k:digest(root/k) for k in files+['rollout.json','uncertainty.json']})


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
