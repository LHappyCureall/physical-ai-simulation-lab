"""V176. Measure actual command substitution separately from changing a score."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from collections import Counter
import os
import numpy as np

from brake_lab.utility import charge
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from steady_lab.interventions import history
from focus_lab.score_trace import load, physical
from repeat_lab.score import outcome
from unified_lab.arm_score import _scan
from . import robot
from pulse_lab.stop import verify_path


def choices(plan):
    d = plan.get('descent128')
    if not d:
        return None
    valid = [(i,r) for i,r in enumerate(d['rows']) if r and not r['blocked']]
    if not valid:
        return None
    cost = {i:r['total_m'] for i,r in valid}
    old = {i:cost[i]-(r['rl_m']-charge(r['rl'],True)) for i,r in valid}
    selected = min(cost,key=cost.get)
    nolearn = min(old,key=old.get)
    if selected!=d['proposed']:
        raise ValueError('Changed proposal')
    return dict(full=selected,norl=nolearn,repriced=sum(cost[i]!=old[i] for i in cost),
                valid=len(valid),survived=selected==d['selected'] and bool(plan['commands']),
                penalty_mm=1000*(old[selected]-old[nolearn]))


def targets(root,split):
    n = robot.protocol('paired')[1][split][1]
    for i in range(n):
        log = read(root/'paired'/split/f'full-{i:03d}.json')
        if len(log['plans'])<3:
            continue
        r = choices(log['plans'][2])
        if r and r['full']!=r['norl'] and r['survived']:
            yield i


def assignments(split,ids):
    # Two independent continuations with opposite within-pair ordering.
    for repeat in (0,1):
        for j,i in enumerate(ids):
            order = robot.order(('full','norl'),split,j+repeat)
            yield i,repeat,i+repeat*100,order


def run(args):
    from . import arm,planner
    from .freeze import snapshot
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'impact')
    if args.count or args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('All affected cases required')
    root = args.out.parent.parent
    split = args.split
    ids = list(targets(root,split))
    if not ids:
        raise ValueError('No changed choices in this scene')
    layouts = robot.protocol('paired')[2](split)
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    b = arm.Bench(args.out,6,scan,robot.arm_layout(split),layouts[0][2],False)
    arm.view.install(b)
    sha = b.calibrate(scan)
    planner.warmup(models,b.inferred,gpu=False)

    def timed(*inputs,**options):
        begin = perf_counter()
        # Hold policy, sensing and controls fixed outside the third decision.
        if inputs[5]=='norl' and inputs[2]!=3:
            inputs = (*inputs[:5],'full',*inputs[6:])
        decision = planner.plan(*inputs,**options)
        decision['planning_ms'] = (perf_counter()-begin)*1000
        return decision

    names = []
    for i,repeat,slot,order in assignments(split,ids):
        z,log = load(root/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        probe = prefix(z)
        for m in order:
            names.append(arm.episode(b,args.out,split,slot,m,*layouts[i],models,
                                     plan=timed,probe=probe,archive=z))
    arm._save(args.out/'manifest.json',dict(split=split,ids=ids,scan_sha256=sha,recordings=names,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),hz=240,
              base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
              base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist()))


def prefix(z):
    n = int(z['ticks'][1])
    snap = {k[5:]:z[k] for k in z if k.startswith('snap_')}
    f = {k:list(z[k][:n+1]) for k in ('state','tcp','q')}
    f.update({k:list(z[k][:n]) for k in ('contact','paddle','phase','command_id','drive')})
    f.update({k:list(z[k][:2]) for k in ('ticks','observed','rgb','depth','burst_rgb','burst_depth')})
    f.update(actions=list(z['actions'][:1]),studio_ticks=[],ticks=[0,n])
    for k in z:
        if k.startswith(('servo_','aux_','pre_')) and k not in ('aux_K','aux_T'):
            f[k] = []
    return ((f,f['observed'][1]),snap)


def inspect(root,split,ids):
    if not ids:
        return []
    dst = root/'impact'/split
    meta = read(dst/'manifest.json')
    expected = [f'{m}-{slot:03d}' for _,_,slot,order in assignments(split,ids) for m in order]
    if (meta['ids']!=ids or meta['recordings']!=expected or meta['split']!=split or
            (dst/'complete.txt').read_text().strip()!='OK' or (dst/'failed.txt').exists()):
        raise ValueError('Incomplete attribution replay')
    scan = _scan(dst/'scan.npz',meta['scan_sha256'])
    layouts = robot.protocol('paired')[2](split)
    rows = []
    for i,repeat,slot,order in assignments(split,ids):
        z,log = load(root/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        key = history(z,log,2)
        picks = choices(log['plans'][2])
        result = {}
        for mode in ('full','norl'):
            trace,record = load(dst/f'{mode}-{slot:03d}',(split,slot,mode))
            physical(trace,record,layouts[i],meta,scan)
            verify_path(trace,record)
            if history(trace,record,2)!=key:
                raise ValueError('Different prefix')
            d = record['plans'][2]['descent128']
            if d['proposed']!=picks[mode]:
                raise ValueError('Predicted fee ablation disagrees with the physical controller')
            cmd = trace['actions'][2] if len(trace['actions'])>=3 else None
            kept = d['selected']==d['proposed'] and cmd is not None
            if kept:
                prior = log['plans'][2]['horizon']['finalists'][picks[mode]]['commands'][0]
                np.testing.assert_allclose(cmd,prior,atol=1.e-7,rtol=0.)
            result[mode] = dict(**outcome(trace['state'],trace['goal']),kept=kept,
                                action=None if cmd is None else cmd.tolist())
        a,b = result['full'],result['norl']
        changed = (a['kept'] and b['kept'] and not np.allclose(a['action'],b['action'],atol=1.e-7,rtol=0.))
        rows.append(dict(split=split,case=i,repeat=repeat,prefix=key,changed=changed,**result))
    return rows


def repeated(records):
    groups = {}
    for r in records:
        groups.setdefault((r['split'],r['case']),[]).append(r)
    distinct = wins = losses = 0
    for group in groups.values():
        if sorted(r['repeat'] for r in group)!=[0,1] or len(set(r['prefix'] for r in group))!=1:
            raise ValueError('Incomplete paired replication')
        losses += int(any(r['norl']['success'] and not r['full']['success'] for r in group))
        if all(r['changed'] for r in group):
            for arm in ('full','norl'):
                np.testing.assert_array_equal(group[0][arm]['action'],group[1][arm]['action'])
            distinct += 1
            wins += int(all(r['full']['success'] and not r['norl']['success'] for r in group))
    return dict(distinct_starts=distinct,stable_wins=wins,ever_lost=losses)


def assess_risk(items):
    if not items:
        return dict(n=0,observed=0,expected=0.,restricted=0,brier=None)
    prob = np.array([r['risk'] for r in items])
    if not ((prob>=0.)&(prob<=1.)).all():
        raise ValueError('Invalid breach probabilities')
    actual = np.array([r['breach'] for r in items])
    return dict(n=len(items),observed=int(actual.sum()),expected=float(prob.sum()),
                restricted=sum(int(r['restricted']) for r in items),brier=float(np.mean((actual-prob)**2)))


def audit(root,publish=False):
    sources = read(root/'scores/sources.json')
    evaluated = []
    reasons,vision = Counter(),Counter()
    decisions,records,experts,enabled = [],[],Counter(),Counter()
    cases = {(r['split'],r['case']):r['full'] for r in read(root/'scores/paired.json')['cases']}
    for split in robot.FAMILIES:
        for i in range(27):
            path = f'paired/{split}/full-{i:03d}.json'
            if digest(root/path)!=sources[path]:
                raise ValueError('Changed capture')
            log = read(root/path)
            for events in log['events']:
                for event in events:
                    experts[event['expert']] += 1
                    for key in ('axes_gain_mm','axes_forward_mm','axes_left_mm','rebuilt','shadow_brake','shadow_stop'):
                        vision[key] += int(bool(event[key]))
                    vision['both'] += int(bool(event['axes_forward_mm'] and event['axes_left_mm']))
                    if event['axes_gain_mm'] and (event['vision_missing'] or event['expert']=='guard'
                                                  or event['shadow_stop']):
                        raise ValueError('Additional compensation outside its safety envelope')
                    enabled[event['expert']] += int(event['joint_active'])
            if len(log['plans'])>=3:
                p = choices(log['plans'][2])
                if p:
                    decisions.append(dict(split=split,case=i,**p))
                    plan = log['plans'][2]
                    d = plan['descent128']
                    targets_here = [r for r in d['rows'] if r and not r['blocked'] and r['rl']['target']]
                    for item in targets_here:
                        estimate = item['rl']['branch']
                        reasons[estimate['reason']] += 1
                        if estimate['restricted'] and estimate['change']>1.e-12:
                            raise ValueError('Restricted action earned a bonus')
                    case = cases[split,i]
                    first = case['first_breach']
                    if (len(log['actions'])<3 or len(targets_here)<2 or
                            (first is not None and first<=log['ticks'][2])):
                        continue
                    chosen = d['rows'][d['selected']]['rl']
                    if chosen['target']:
                        a = chosen['branch']
                        evaluated.append(dict(split=split,case=i,risk=a['contact_risk'],
                            high=plan['estimated_friction']>=.355,restricted=a['restricted'],breach=case['breach']))
        records += inspect(root,split,list(targets(root,split)))
    changed = [r for r in records if r['changed']]
    counts = dict(**repeated(records),choices=len(decisions),valid=sum(r['valid'] for r in decisions),
                  repriced=sum(r['repriced'] for r in decisions),
                  reranked=sum(r['full']!=r['norl'] for r in decisions),survived=len(records),
                  distinct=len(changed),wins=sum(r['full']['success'] and not r['norl']['success'] for r in changed),
                  lost=sum(r['norl']['success'] and not r['full']['success'] for r in changed))
    contacts = dict(all=assess_risk(evaluated),high=assess_risk([r for r in evaluated if r['high']]),
                    by_family={s:assess_risk([r for r in evaluated if r['split']==s]) for s in robot.FAMILIES},
                    rows=evaluated)
    data = dict(counts=counts,feedback=dict(vision),reasons=dict(reasons),contacts=contacts,experts=dict(experts),active=dict(enabled),rows=records,decisions=decisions,
                files={p.relative_to(root).as_posix():digest(p) for p in sorted((root/'impact').glob('*/*'))
                       if p.suffix in ('.json','.npz')})
    dest = root/'scores/impact.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,data)
    else:
        compare(data,read(dest),'credit ablation')
    print(counts,experts,enabled)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--schedule',action='store_true')
    args = cli.parse_args()
    if args.schedule:
        for s in robot.FAMILIES:
            if list(targets(args.root,s)):
                print(s)
    else:
        audit(args.root,args.publish)
