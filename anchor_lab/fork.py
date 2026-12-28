"""V108. Change only post-probe admission, then use the full policy in both branches."""
from argparse import ArgumentParser
from copy import deepcopy
import sys

import numpy as np

from budget_lab import branch
from horizon_lab.replay import check
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from tandem_lab.explore import DESIGN,MODES
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import planner,robot
from .promotion import assets

ROOT = robot.ROOT/'forks'
DESIGN_FILE = ROOT/'design.json'
history = branch.history


def source(split,i):
    return robot.ROOT/'paired'/split/f'full-{i:03d}'


def advance(cache,plan,k):
    branch.advance(cache,plan,k)
    cache['cautious'] = planner.risk(plan)


def intervene(plan,mode,spec,start,goal):
    if mode not in MODES or spec['fork_index']!=1 or spec['selected']!=plan['horizon']['selected']:
        raise ValueError('Wrong source plan')
    selected = deepcopy(plan if mode=='factual' else spec['counterfactual'])
    h = selected['horizon']
    f = h['finalists'][h['selected']]
    if (not f['feasible'] or f['peak_mm']>20. or f['commands']!=selected['commands']
            or h['vector']['fallback']!=(spec['fallback'] if mode=='factual' else not spec['fallback'])):
        raise ValueError('Unexpected intervention')
    selected['forced_choice'] = mode
    return selected


def contrast(split,i,scan,models):
    path = source(split,i)
    plans = read(path.with_suffix('.json'))['plans']
    if len(plans)<2 or not plans[1].get('commands'):
        return None
    observed_plan = plans[1]
    h = observed_plan['horizon']
    v = h['vector']
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        obs = [estimate(z['rgb'][k],z['depth'][k],*scan,tabletop=True) for k in (0,1)]
        np.testing.assert_allclose(obs,z['observed'][:2],rtol=0.,atol=1.e-6)
        lo,hi = z['ticks'][:2]
        impulse = float(z['paddle'][lo:hi].sum(dtype=np.float64))
        goal = z['goal']
    events = [(obs[0],np.asarray(plans[0]['commands'][0]),obs[1],impulse)]
    def choose(mode,force_on=False):
        advance(models[2],plans[0],0)
        return planner.plan(obs[1],goal,4,models,scan[2],mode,events,force_on=force_on)
    expected = dict(observed_plan)
    expected.pop('planning_ms')
    check(choose('full'),expected,'Archived decision')
    other = choose('nofallback') if v['fallback'] else choose('full',True)
    if not other['commands'] or np.allclose(other['commands'][0],observed_plan['commands'][0],
                                             atol=1.e-7,rtol=0.):
        return None
    alt = other['horizon']
    if alt['vector']['fallback']==v['fallback']:
        return None
    hashes = {ext:digest(path.with_suffix('.'+ext)) for ext in ('json','npz')}
    return dict(case=i,fork_index=1,selected=h['selected'],alternative=alt['selected'],
                fallback=v['fallback'],switch=h['body']!=alt['body'],support=v['support'],
                gap_mm=1000.*(other['cost_m']-observed_plan['cost_m']),
                hashes=hashes,counterfactual=other)


def design():
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    panels = {}
    try:
        for split in DESIGN:
            src = robot.ROOT/'paired'/split
            scan = _scan(src/'scan.npz',read(src/'manifest.json')['scan_sha256'])
            # Prioritize admitted fallbacks and then low predicted support. Only
            # the probe and its immediate planning trace enter the selection.
            ranked = []
            for i in range(robot.BLOCKS['paired'][1]):
                plans = read(source(split,i).with_suffix('.json'))['plans']
                if len(plans)>1 and plans[1].get('commands'):
                    v = plans[1]['horizon']['vector']
                    ranked.append((not v['fallback'],v['support'],i))
            cases = []
            for _,__,i in sorted(ranked):
                spec = contrast(split,i,scan,models)
                if spec is None:
                    continue
                spec['order'] = list(MODES if (len(cases)+DESIGN.index(split))%2==0 else MODES[::-1])
                cases.append(spec)
                if len(cases)==3:
                    break
            if len(cases)!=3:
                raise ValueError(f'Too few distinct interventions in {split}')
            panels[split] = dict(split=split,models=assets(),cases=cases)
    finally:
        models[2]['engine'].close()
    return panels


def schedule(split):
    panel = read(DESIGN_FILE)[split]
    if panel['models']!=assets() or panel['split']!=split:
        raise ValueError('Stale intervention design')
    return panel


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V108 intervention',origin='V108')


def effects():
    rows = read(ROOT/'results.json')['cases']
    table = {s:{c['case']:c for c in schedule(s)['cases']} for s in DESIGN}
    pairs = []
    for r in rows:
        spec = table[r['split']][r['case']]
        on,off = ('factual','alternative') if spec['fallback'] else ('alternative','factual')
        pairs.append(dict(split=r['split'],case=r['case'],active=spec['fallback'],
                          enabled=r[on],disabled=r[off]))
    def report(subset):
        def metrics(key):
            return dict(passes=sum(row[key]['joint'] for row in subset),
                        breaches=sum(row[key]['peak_mm']>20. for row in subset),
                        mean_final_mm=float(np.mean([row[key]['final_mm'] for row in subset]))
                        if subset else None)
        return dict(pairs=len(subset),enabled=metrics('enabled'),disabled=metrics('disabled'),
                    gains=sum(r['enabled']['joint'] and not r['disabled']['joint'] for r in subset),
                    losses=sum(r['disabled']['joint'] and not r['enabled']['joint'] for r in subset))
    return dict(all=report(pairs),triggered=report([p for p in pairs if p['active']]),
                design=digest(DESIGN_FILE),results=digest(ROOT/'results.json'),cases=pairs)


if __name__=='__main__':
    from tandem_lab import explore_audit
    from . import fork
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.prepare:
        if DESIGN_FILE.exists():
            raise FileExistsError(DESIGN_FILE)
        ROOT.mkdir(parents=True,exist_ok=True)
        save(DESIGN_FILE,design())
    else:
        check(design(),read(DESIGN_FILE),'Fallback design')
        explore_audit.audit(ROOT,publish=args.publish,branch=fork,controller=planner,bench=robot)
        result = effects()
        if args.publish:
            save(ROOT/'effects.json',result)
        else:
            check(result,read(ROOT/'effects.json'),'Fallback effects')
        print(result['all'],result['triggered'])
