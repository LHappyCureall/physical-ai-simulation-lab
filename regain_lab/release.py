"""Fail closed unless independent, intact outcomes meet all registered gates."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from .records import sources
from . import robot,criteria,routing
from .freeze import snapshot


def decision(root):
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'controller')
    base = root/'scores'
    compare(sources(root),read(base/'sources.json'),'qualification, paired and control captures')
    report = read(base/'summary.json')
    counts = read(base/'replay.json')['total']
    if counts['trials']!=480:
        raise ValueError('Incomplete replay')
    t = read(root/'rollout.json')['targets']
    evidence = read(robot.ROOT/'returns/fit.json')
    archive = robot.ROOT/'branches/audit.json'
    if evidence['source']!=digest(archive):
        raise ValueError('Mismatched fitted archive')
    if evidence['weights']!=digest(robot.RETURNS):
        raise ValueError('Policy weights changed after fitting')
    for key,sha in evidence['history'].items():
        if digest(robot.ROOT.parent/key)!=sha:
            raise ValueError('Historical risk source changed')
    pairs = read(archive)
    for key,sha in pairs['files'].items():
        path = (robot.v172.ROOT/'paired'/key.removeprefix('source/') if key.startswith('source/')
                else robot.ROOT/'branches'/key)
        if digest(path)!=sha:
            raise ValueError('Altered physical branch')
    exact = len({r['prefix'] for r in pairs['rows']})
    usable = {(r['split'],r['source'],r['repeat']) for r in pairs['rows'] if r['eligible']}
    included = {(r['split'],r['source'],r['repeat']) for r in evidence['rows']}
    if included != usable or len(included)!=len(evidence['rows']):
        raise ValueError('Learning used a replaced or missing assignment')
    credit = read(base/'impact.json')
    for key,sha in credit['files'].items():
        if digest(root/key)!=sha:
            raise ValueError('Altered action replay')
    twins = report['ablate']['repeat']['physical']
    result = criteria.review(report['gate'],report['paired'],exact,t['four_step_windows'],
                             t['upper_ci95_deg'],twins,read(base/'routes.json'),routing.eligible(evidence),credit['counts'])
    files = ['scores/'+name+'.json' for name in ('gate','paired','ablate','sources','summary','replay','sensing','rebuild','tails','twins','changes','routes','impact','effects','stops','runout')]
    return dict(**result,exact_decisions=exact,closed_loop_matches=twins,counts=counts,
                inputs={k:digest(root/k) for k in files+['rollout.json','uncertainty.json','eligibility.json']} |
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
