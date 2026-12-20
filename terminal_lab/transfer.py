"""Cross target friction on the last eight resets of each scene family."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from continual_lab import robot as v51
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot
from .robot import MODEL,PRIOR,HARD,EVENT,VIABILITY,UNIFORM,BUDGET

IDS = tuple(range(46,54))


def protocol(block):
    if block!='swap':
        raise ValueError('Expected the crossed target friction diagnostic')
    modes,splits,generate = robot.protocol('paired')
    crossed = {s:(splits[s][0],len(IDS),splits[other][2],splits[s][3])
               for s,other in [('low','high'),('high','low')]}

    def cases(split):
        original = generate(split)
        selected = []
        for i in IDS:
            state,goal,props = original[i]
            changed = props.copy()
            changed[0,1] = crossed[split][2]
            selected.append((state,goal,changed))
        return selected

    return modes,crossed,cases


def run(args):
    from passage_lab import servo
    from refine_lab.arm import collect
    from . import planner
    if (args.split not in ('low','high') or args.studio or args.count is not None
            or args.renders!=6 or digest(args.model)!=digest(MODEL)
            or tuple(args.modes)!=protocol('swap')[0]):
        raise ValueError('Use both controllers and the fixed V56 setup')
    collect(args,'swap',planner,protocol,label='V56 swap',select_servo=servo.select,
            shapes=robot.arm_layout,extra=dict(original_case=list(IDS),
                target_mu=protocol('swap')[1][args.split][2],policy_sha256=digest(robot.POLICY),
                hard_sha256=digest(HARD),onset_sha256=digest(robot.ONSET),v51_sha256=digest(v51.MODEL),
                viability_sha256=digest(VIABILITY),servo_hz=15,servo_low_hz=7.5,
                feedback='Same V56 controller, target friction exchanged between scene families.'))


def aggregate(rows):
    summary = {}
    for m in ('v46','full'):
        group = [r for r in rows if r['mode']==m]
        by_mu = {}
        for key in ('low','high'):
            by_mu[key] = dict(successes=sum(r[key]['success'] for r in group),
                              breaches=sum(r[key]['peak_mm']>20 for r in group),
                              mean_final_mm=float(np.mean([r[key]['final_mm'] for r in group])))
        summary[m] = dict(pairs=len(group),**by_mu,
            gained=sum(not r['low']['success'] and r['high']['success'] for r in group),
            lost=sum(r['low']['success'] and not r['high']['success'] for r in group))
    return summary


def audit(root,publish=False):
    from continual_lab.score_replay import _recordings
    from fidelity_lab.native import Verifier
    from passage_lab import score as common,servo
    from reach_lab.robot import V33_WEIGHTS
    from . import planner,score
    modes,splits,generate = protocol('swap')
    paired = read(root/'scores/paired.json')['cases']
    models = planner.load_models()
    models[2]['engine'] = Verifier(V33_WEIGHTS,workers=3)
    rows,checks,sources = [],{},{}
    try:
        for split in ('low','high'):
            src = root/'swap'/split
            extra = dict(policy=robot.POLICY,onset=robot.ONSET,v51=v51.MODEL)
            meta = read(src/'manifest.json')
            if meta['original_case']!=list(IDS) or meta['target_mu']!=splits[split][2]:
                raise ValueError('Inconsistent crossed setup')
            captures,_,_ = common.collect(src,'swap',split,partial=False,bench=sys.modules[__name__],
                select=servo.select,extra=extra,annotate=score.annotate)
            from unified_lab.arm_score import _scan
            score._scene(_scan(src/'scan.npz',meta['scan_sha256'])[2],'paired',split)
            for f in sorted(src.iterdir()):
                if f.suffix in ('.json','.npz'):
                    sources[f.relative_to(root).as_posix()] = digest(f)
            checks[split] = _recordings((src,'swap',split,modes,enumerate(generate(split))),
                                        planner,models,inspect=False)
            for j,case in enumerate(captures):
                old = next(c for c in paired if (c['split'],c['case'])==(split,IDS[j]))
                for mode in modes:
                    with np.load(src/f'{mode}-{j:03d}.npz') as a, np.load(
                            root/'paired'/split/f'{mode}-{IDS[j]:03d}.npz') as b:
                        for key in ('initial','goal'):
                            np.testing.assert_array_equal(a[key],b[key])
                    def values(q):
                        return {k:q[mode][k] for k in ('final_mm','peak_mm','success')}
                    low,high = (old,case) if split=='low' else (case,old)
                    rows.append(dict(family=split,paired_index=IDS[j],swap_index=j,mode=mode,
                                     low=values(low),high=values(high)))
    finally:
        models[2]['engine'].close()
    result = dict(original_ids=list(IDS),friction=dict(low=.173,high=.493),rows=rows,replay=checks,
                  summary=aggregate(rows),families={s:aggregate([r for r in rows if r['family']==s])
                                                   for s in ('low','high')},sources=sources)
    path = root/'swap'/'summary.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V56 transfer')
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--publish',action='store_true')
    print(audit(**vars(parser.parse_args()))['summary'])
