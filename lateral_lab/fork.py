"""Restore both a directional and a standard proposal. Audit seed changes separately."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

from budget_lab.branch import advance, history
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import servo
from pose_lab.audit import read, compare
from reach_lab import planner as reach
from . import robot,planner
from .promotion import assets

DESIGN = robot.FAMILIES
MODES = ('factual','alternative')
SWAP = ('updated','seed')
CONTROL = ('trained','control')
ROOT = robot.ROOT/'forks'


def source(split,i):
    return robot.ROOT/'paired'/split/f'full-{i:03d}'


def changed(p):
    """Best feasible command from the other generator on this saved pool."""
    h = p.get('horizon',{})
    if not h.get('lateral') or not h.get('side_proposed'):
        return None
    pool = h['finalists']
    active = [i for i,r in enumerate(pool) if r['feasible']]
    x = min(active,key=lambda i:pool[i]['cost_m'])
    if x!=h['selected'] or pool[x]['commands'][0]!=p['commands'][0]:
        raise ValueError('Unverifiable action')
    other = [i for i in active if pool[i]['side']!=pool[x]['side']
             and pool[i]['commands'][0]!=pool[x]['commands'][0]]
    if other:
        return x,min(other,key=lambda i:pool[i]['cost_m'])


def unique(choices):
    """First available layout at each push stage, without reuse within a contrast."""
    used = set()
    for k in (2,3,4):
        for item in choices:
            if item[1]==k and item[0] not in used:
                used.add(item[0])
                yield item
                break


def select(logs):
    choices = []
    for i,plans in enumerate(logs):
        for k,p in enumerate(plans[2:],start=2):
            choice = changed(p)
            if choice is not None:
                choices.append((i,k,*choice))
    # Favor cases that actually executed a new directional contact.
    choices.sort(key=lambda r:not logs[r[0]][r[1]]['horizon']['finalists'][r[2]]['side'])
    yield from unique(choices)


def policy_changes(split,logs,checkpoint='seed'):
    """Enumerate the commands changed by swapping one frozen checkpoint."""
    from .learn_audit import load,rerank
    nets,_ = load()
    for i,plans in enumerate(logs):
        with np.load(source(split,i).with_suffix('.npz'),allow_pickle=False) as data:
            observed,goal = data['observed'],data['goal']
        for k,p in enumerate(plans[2:],start=2):
            if not p['commands']:
                continue
            picks = rerank(nets,p,observed[k],observed[0],goal,5-k)
            a,b = (picks[name] for name in ('weights',checkpoint))
            if a['command']!=b['command']:
                yield i,k,a['index'],b['index']


def first_per_layout(changes):
    """Supplementary no-gradient contrast, earliest disputed command per layout."""
    used = set()
    for item in changes:
        if item[0] not in used:
            used.add(item[0])
            yield item


def schedule(split):
    folder = robot.ROOT/'paired'/split
    if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
        raise ValueError('Require a completed primary split')
    logs = [read(source(split,i).with_suffix('.json'))['plans'] for i in range(robot.BLOCKS['paired'][1])]
    cases = []
    choices = [(MODES,*r) for r in select(logs)]+[(SWAP,*r) for r in unique(list(policy_changes(split,logs)))]
    choices.extend((CONTROL,*r) for r in first_per_layout(policy_changes(split,logs,'control')))
    for modes,i,k,x,y in choices:
        order = list(modes)
        if (len(cases)+DESIGN.index(split))%2:
            order.reverse()
        hashes = {ext:digest(source(split,i).with_suffix('.'+ext)) for ext in ('npz','json')}
        cases.append(dict(case=i,fork_index=k,selected=x,alternative=y,order=order,hashes=hashes))
    if len({(r['case'],m) for r in cases for m in r['order']})!=2*len(cases):
        raise ValueError('Fork file collision')
    return dict(split=split,models=assets(),seed_sha256=digest(robot.MODEL.with_name('seed.npz')),
                control_sha256=digest(robot.MODEL.with_name('control.npz')),cases=cases)


def intervene(plan,mode,spec,start,goal):
    if mode not in spec['order']:
        raise ValueError('Unknown intervention')
    if mode in SWAP+CONTROL:
        h = plan['horizon']
        x,y = spec['selected'],spec['alternative']
        a,b = (h['finalists'][j] for j in (x,y))
        if (h['selected']!=x or not a['feasible'] or not b['feasible']
                or a['commands'][0]==b['commands'][0] or a['commands'][0]!=plan['commands'][0]):
            raise ValueError('Invalid policy disagreement')
    elif mode not in MODES or changed(plan)!=(spec['selected'],spec['alternative']):
        raise ValueError('Not a valid disagreement')
    p = deepcopy(plan)
    if mode in ('alternative','seed','control'):
        h = p['horizon']
        pick = spec['alternative']
        f = h['finalists'][pick]
        u = f['commands']
        bend = reach._routes(np.array(f['path'][:1]),start,goal)[0]
        route = 'move' if f['body'] else ('detour' if len(u)>1 and bend>.010 else 'direct')
        h.update(selected=pick,route=route,**{key:f[key] for key in ('body','q','risk','peak_mm')})
        p.update(commands=u,predicted=f['path'],cost_m=f['cost_m'],sigma_mm=f['sigma_mm'])
        policy = servo.select('full',spec['fork_index'],p)
        p['requested_hz'] = 0. if policy is None else 7.5 if policy is servo.Sparse else 15.
    p['forced_choice'] = mode
    return p


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,label='V96 fork',origin='V96')


def pair(folder,meta,spec,scan,models,archive):
    from budget_lab.branch_score import run_one,delta
    split,i,k = meta['split'],spec['case'],spec['fork_index']
    path = source(split,i)
    for ext,sha in spec['hashes'].items():
        if archive[path.with_suffix('.'+ext).relative_to(robot.ROOT).as_posix()]!=sha:
            raise ValueError('Primary archive changed')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
        src = dict(data)
    original = read(path.with_suffix('.json'))
    from horizon_lab.score_metrics import measurements
    physical,_ = measurements(src)
    result = dict(split=split,case=i,push=k+1,archived_pass=physical['success'])
    restored = []
    modes = CONTROL if 'control' in spec['order'] else SWAP if 'seed' in spec['order'] else MODES
    for mode in modes:
        summary,z = run_one(folder,spec,mode,src,original,meta,scan,models,
                            branch=sys.modules[__name__],robot=robot,planner=planner)
        from .learn import frame
        _,across = frame(src['state'][0],src['goal'])
        x0 = z['state'][z['ticks'][k],0,:2]
        x1 = z['state'][z['ticks'][k+1],0,:2]
        summary['before_mm'] = float(abs((x0-src['goal'])@across)*1000.)
        summary['after_mm'] = float(abs((x1-src['goal'])@across)*1000.)
        pool = original['plans'][k]['horizon']['finalists']
        j = spec['selected' if mode in ('factual','updated','trained') else 'alternative']
        summary['side'] = pool[j]['side']
        summary['index'] = j
        result[mode] = summary
        restored.append(z)
    t = int(src['ticks'][k])
    a,b = restored
    for key in ('state','q'):
        np.testing.assert_array_equal(a[key][t],b[key][t])
    np.testing.assert_allclose(a['tcp'][t],b['tcp'][t],atol=1.e-6,rtol=0.)
    result['vision_delta'] = delta(a['observed'][k],b['observed'][k])
    return result


def audit(root=ROOT,publish=False):
    from unified_lab.arm_score import _scan
    path = root/'results.json'
    if publish and path.exists():
        raise FileExistsError(path)
    archive = read(robot.ROOT/'scores/sources.json')
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    cases,swaps,controls,files = [],[],[],{}
    try:
        for s in DESIGN:
            folder = root/s
            design = schedule(s)
            meta = read(folder/'manifest.json')
            expected = [f"{m}-{r['case']:03d}" for r in design['cases'] for m in r['order']]
            if (meta['recordings']!=expected or (folder/'complete.txt').read_text().strip()!='OK'
                    or (folder/'failed.txt').exists() or read(folder/'schedule.json')!=design
                    or any(meta[key]!=val for key,val in design.items())):
                raise ValueError('Fork roster mismatch')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            for item in design['cases']:
                group = (controls if 'control' in item['order'] else
                         swaps if 'seed' in item['order'] else cases)
                group.append(pair(folder,meta,item,scan,models,archive))
            files.update({s+'/'+p.name:digest(p) for p in sorted(folder.iterdir())
                          if p.suffix in ('.npz','.json')})
    finally:
        models[2]['engine'].close()
    stats = {m:dict(passes=sum(c[m]['joint'] for c in cases),
                    breaches=sum(c[m]['peak_mm']>20. for c in cases)) for m in MODES}
    stats.update(pairs=len(cases),closer=sum(c['factual']['final_mm']<c['alternative']['final_mm'] for c in cases),
                 gains=sum(c['factual']['joint'] and not c['alternative']['joint'] for c in cases),
                 losses=sum(c['alternative']['joint'] and not c['factual']['joint'] for c in cases))
    stats.update(repeat_verdict_changes=sum(c['factual']['joint']!=c['archived_pass'] for c in cases),
                 repeat_delta_mm={k:max((c['factual'][k]['mm'] for c in cases),default=None)
                                  for k in ('repeat_first','repeat_final')})
    by_source = {}
    for key,flag in [('directional',True),('standard',False)]:
        runs = [c[m] for c in cases for m in MODES if c[m]['side']==flag]
        if len(runs)!=len(cases):
            raise ValueError('Mixed sources in intervention')
        by_source[key] = dict(passes=sum(r['joint'] for r in runs),
                              breaches=sum(r['peak_mm']>20 for r in runs),
                              reduced=sum(r['before_mm']>r['after_mm'] for r in runs),
                              mean_after_mm=float(np.mean([r['after_mm'] for r in runs])) if runs else None)
    result = dict(cases=cases,policy_swaps=swaps,control_swaps=controls,
                  by_source=by_source,summary=stats,files=files)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Rescored physical decisions')
    print(stats)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
