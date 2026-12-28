"""V112 independent proposal, support and all-tick physical audit."""
from argparse import ArgumentParser
from functools import partial as bind
import json
from pathlib import Path

import numpy as np

from horizon_lab import score as horizon
from sequence_lab.score import _solver
from lateral_lab import learn as late, score as lateral
from passage_lab import score as common
from pose_lab.audit import read
from reach_lab import contact
from tandem_lab import learn as second, score as previous
from unified_lab.arm_score import _scan
from . import learn,robot
from .score_protocol import (DESIGN,FAMILIES,paired_generation,policy,recovery,screening,
                             validate_record,verify_cases,verify_schedule)


def _rejected(plan,mode,state,layout,k,goal):
    """Recheck even the discarded primary queues against all five material traces."""
    from .planner import short_contacts
    h = plan['horizon']
    retry = h['rescue']
    candidates,_,_ = short_contacts(state,goal,contact.frame(state,layout),plan['estimated_friction'])
    if len(candidates)!=retry['proposed']:
        raise ValueError('Unexpected number of short recovery contacts')
    if retry['retained']:
        for f in h['finalists']:
            if len(f['commands'])!=1 or not np.any(np.all(np.isclose(
                    candidates,f['commands'][0],atol=1.e-8,rtol=0.),axis=1)):
                raise ValueError('Recovery action absent from the measured contact geometry')
    primary = retry['primary']
    solver = _solver(primary['solver'])
    if primary['stage']!=h['stage'] or primary['cap']!=h['cap'] or primary['selected'] is not None:
        raise ValueError('Wrong primary search')
    original = dict(horizon=primary,commands=[],evaluated=solver['ticks']//60)
    if horizon._review(original,mode,5-k,state,layout,shared=True):
        raise ValueError('Retried a feasible primary plan')
    if not retry['retained'] and h['finalists']!=primary['finalists']:
        raise ValueError('Changed the primary search without a second pool')
    pool = [dict(body=f['body'],first=f['commands'][0],generated=f['generated'],
                 feasible=f['feasible'],peak_mm=f['peak_mm']) for f in primary['finalists']]
    proof = dict(review=pool,solver=solver,proposed=sum(q['proposed'] for q in primary['levels']))
    return dict(primary=proof,proposed=retry['proposed'],retained=retry['retained'],success=retry['success'])


def review(s,p,mode,obs,goal,*,net,weights,layout):
    """Rebuild all learned rays before selection, then attribute each surviving first contact."""
    h = p['horizon']
    previous.review(s,p,policy(mode),obs,goal,net=net)
    if mode=='v46':
        if any(k in h for k in ('vector','warning','rescue')) or any(f.get('generated') for f in h['finalists']):
            raise ValueError('Baseline received learned actions')
        return
    v = h['vector']
    s.update(vector=v,angular=h.get('warning'))
    if 'rescue' in h:
        s['rescue'] = _rejected(p,mode,obs[s['stroke']],layout,s['stroke'],goal)
    for f,r in zip(h['finalists'],s['review'],strict=True):
        r['generated'] = f['generated']
    if s['queue_length']:
        s['fees']['generated'] = v['selected']
    validate_record(s,mode)
    if s['stroke']!=1:
        return
    if not v['allow_neighbor']:
        raise ValueError('Unexpected earlier neighbor action')
    state = obs[1]
    net = weights['control' if mode=='nolearn' else 'model']
    inputs = (net,state,obs[0],goal,contact.frame(state,layout),p['estimated_friction'])
    support = learn.support(*inputs,scores_mm=v['scores_mm'],generated=v['generated'])
    np.testing.assert_allclose([v['support'],v['cutoff']],[support,learn.threshold(net)],
                               atol=1.e-9,rtol=0.)
    actions,bodies = learn.propose(*inputs,allow_neighbor=True,limit=16)
    offered = v['proposals']
    if len(offered)!=len(actions):
        raise ValueError('Wrong number of learned proposals')
    if offered:
        np.testing.assert_array_equal([q['body'] for q in offered],bodies)
        np.testing.assert_allclose([q['command'] for q in offered],actions,atol=1.e-8,rtol=0.)


def study(cases,modes):
    out = previous.study(cases,modes)
    for mode in modes:
        rows = [r[mode] for r in cases]
        out[mode]['screening'] = screening(rows,mode)
        out[mode]['recovery'] = recovery(rows)
    if 'v46' in modes and 'full' in modes:
        out['paired']['v46_vs_full']['generation'] = paired_generation(cases)
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    src = Path(src)
    layout = _scan(src/'scan.npz',read(src/'manifest.json')['scan_sha256'])[2]
    weights = dict(model=learn.load(robot.MODEL),control=learn.load(robot.CONTROL))
    validate = bind(review,net=second.load(robot.SECOND),weights=weights,layout=layout)
    inspect = bind(lateral.annotate,net=late.load(robot.SEED),inspect=validate)
    return lateral.evaluate(src,block,split,partial=partial,schedule=schedule,bench=robot,measure=study,
        inspect=inspect,extra=dict(seed=robot.SEED,second=robot.SECOND,control=robot.CONTROL,basegen=robot.BASEGEN))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v112']!=120 or counts['v112_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    return lateral.summarize(studies,bench=robot,design=DESIGN,counts=independent)


def audit(root,*,publish=False):
    return common.audit(root,publish=publish,evaluate_both=evaluate_both,summarize=summarize,
                        independence=independent)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=DESIGN)
    cli.add_argument('--split',choices=FAMILIES)
    cli.add_argument('--partial',action='store_true',help='Inspect a completed shortened capture with a manifest')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src,args.block,args.split,partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root,args.block)
    else:
        result = audit(args.root,publish=args.publish)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','cohorts')},allow_nan=False))
