"""Supplementary V156 diagnosis. Follow learned credit from candidate to execution."""
from argparse import ArgumentParser
from pathlib import Path

from brake_lab.utility import charge
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read

FIELDS = ('valid', 'supported', 'margin', 'updated', 'repriced', 'reranked',
          'issued', 'issued_update', 'proposal_survived')


def decision(plan):
    """Keep all other costs, hard vetoes and the observed shortlist fixed."""
    check = plan.get('descent128')
    if not check:
        if plan['commands']:
            raise ValueError('Command without contact review')
        return dict.fromkeys(FIELDS, 0)
    rows = check['rows']
    valid = [i for i, r in enumerate(rows) if r and not r['blocked']]
    branches = {i: rows[i]['rl']['branch'] for i in valid}
    margin = {i for i, b in branches.items() if b['support'] and abs(b['mean']) > 1.28*b['sd']+.015}
    updated = {i for i, b in branches.items() if b['change'] != 0.}
    if not updated <= margin:
        raise ValueError('Update without bootstrap support')
    delta = {i: rows[i]['rl_m'] - charge(rows[i]['rl'], True) for i in valid}
    best = min(valid, key=lambda i: rows[i]['total_m'], default=None)
    old = min(valid, key=lambda i: rows[i]['total_m']-delta[i], default=None)
    issued = check['selected']
    if (best != check['proposed'] or bool(plan['commands']) != (issued is not None)
            or (issued is not None and issued not in valid)):
        raise ValueError('Inconsistent online selection')
    return dict(valid=len(valid), supported=sum(b['support'] for b in branches.values()),
                margin=len(margin), updated=len(updated), repriced=sum(d != 0. for d in delta.values()),
                reranked=int(best != old), issued=int(issued is not None),
                issued_update=int(issued in updated),
                proposal_survived=int(best != old and issued == best))


def counts(rows):
    return {k: sum(r[k] for r in rows) for k in FIELDS}


def run(root, publish=False):
    src = root/'scores/paired.json'
    inputs = read(root/'scores/sources.json')
    report = dict(pairs=digest(src), decisions=[])
    details = report['decisions']
    for case in read(src)['cases']:
        scene, n = case['split'], case['case']
        path = f'paired/{scene}/full-{n:03d}.json'
        if digest(root/path) != inputs[path]:
            raise ValueError('Recording modified after scoring')
        log = read(root/path)
        for k, plan in enumerate(log['plans'][1:3], 1):
            r = decision(plan)
            if bool(r['issued']) != (k < len(log['actions'])):
                raise ValueError('Missing actual push')
            if r['issued']:
                compare(plan['commands'][0], log['actions'][k], 'issued push')
            details.append(dict(scene=scene, case=n, push=k+1,
                                result=('same' if case['full']['success'] == case['v148']['success']
                                        else 'gain' if case['full']['success'] else 'loss'), **r))
    report['totals'] = {
        name: {str(k): counts([r for r in details if r['push'] == k and (name == 'all' or r['scene'] == name)])
               for k in (2, 3)} for name in ('all', 'low', 'high', 'west', 'east')}
    dest = root/'scores/credit.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest, report)
    else:
        compare(report, read(dest), 'supplementary action credit')
    print(report['totals']['all'])


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--publish', action='store_true')
    run(**vars(p.parse_args()))
