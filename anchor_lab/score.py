"""V108 independent proposal, support and all-tick physical audit."""
from argparse import ArgumentParser
from functools import partial as bind
import json
from pathlib import Path

import numpy as np

from lateral_lab import learn as late, score as lateral
from passage_lab import score as common
from pose_lab.audit import read
from reach_lab import contact
from tandem_lab import learn as second, score as previous
from unified_lab.arm_score import _scan
from . import learn,robot
from .score_protocol import (DESIGN,FAMILIES,paired_generation,policy,screening,
                             validate_record,verify_cases,verify_schedule)


def review(s,p,mode,obs,goal,*,net,weights,layout):
    """Rebuild all learned rays before selection, then attribute each surviving first contact."""
    h = p['horizon']
    previous.review(s,p,policy(mode),obs,goal,net=net)
    if mode=='v46':
        if 'vector' in h or any(f.get('generated') for f in h['finalists']):
            raise ValueError('Baseline received learned actions')
        return
    v = h['vector']
    s.update(deployed=mode,vector=v)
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
    net = weights['control' if mode=='norl' else 'model']
    inputs = (net,state,obs[0],goal,contact.frame(state,layout),p['estimated_friction'])
    np.testing.assert_allclose([v['support'],v['cutoff']],[learn.support(*inputs),learn.threshold(net)],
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
        out[mode]['screening'] = screening([r[mode] for r in cases],mode)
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
    if counts['v108']!=120 or counts['v108_gate']!=12:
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
