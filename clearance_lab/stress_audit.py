"""Recreate V61 pilot commands from live RGB-D and score the eight fresh stress pairs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab import robot as v60
from budget_lab.probe_audit import PHASES,THRESHOLDS
from object_lab.arm_score import _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from pose_lab.arm_score import _evidence,_pose_error
from recursive_lab.robot import V22_WEIGHTS
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import stress
from .probe_audit import measured,nominal_gap


def selection():
    """Use all historical V60 descent contacts and check both archived arms."""
    rows = read(v60.ROOT/'probe.json')['v60']['cases']
    expected = [(s,i) for s,ids in stress.CASES.items() for i in ids]
    modes = ('v46','full')
    original = [(r['scene'],r['case']) for r in rows if
                any(r[m]['flags']['descent_contact'] for m in modes)]
    if len(rows)!=108 or original!=expected:
        raise ValueError('Unexpected V60 stress cases')
    for row in rows:
        s,i = row['scene'],row['case']
        if (s,i) not in expected:
            continue
        for mode in modes:
            path = v60.ROOT/'paired'/s/f'{mode}-{i:03d}.npz'
            if digest(path)!=row[mode]['source']['npz']:
                raise ValueError('Historical source changed')
            with np.load(path,allow_pickle=False) as z:
                n = int(z['ticks'][1])
                hits = z['paddle'][:n,0]>THRESHOLDS['contact_ns']
                if not hits[z['phase'][:n]==1].any():
                    raise ValueError('Missing historical descent contact')
    return expected


def manifest(folder,split,spec):
    seed,_,_,shape_ids = spec
    meta = read(folder/'manifest.json')
    names = [f'{m}-{i:03d}' for i,m in stress.schedule(split)]
    expected = dict(block='stress',split=split,seed=seed,cases=list(stress.CASES[split]),
                    modes=list(stress.MODES),recordings=names,shape_ids=list(shape_ids),
                    model_sha256=digest(v60.MODEL),v22_sha256=digest(V22_WEIGHTS),
                    phases=list(PHASES),hz=240,renders=6,stroke_budget=1,controller_budget=5,
                    margin_mm=8.)
    if (not meta.get('isaac') or any(meta[k]!=v for k,v in expected.items())
            or (folder/'complete.txt').read_text().strip()!='OK'
            or (folder/'failed.txt').exists()):
        raise ValueError('Unexpected or incomplete capture')
    for ext,base in [('npz','scan'),('json','manifest')]:
        if {p.stem for p in folder.glob('*.'+ext)}!=set(names+[base]):
            raise ValueError('Unpaired recordings')
    old = read(v60.ROOT/'paired'/split/'manifest.json')
    for k in ('base_mass_kg','base_inertia_kg_m2'):
        np.testing.assert_allclose(meta[k],old[k],atol=1.e-9,rtol=1.e-4)
    return meta


def replay(z,scan,mode,models,logged):
    """Compute the opener before looking at any simulator state."""
    K,T,cells = scan
    np.testing.assert_array_equal(z['K'],K)
    np.testing.assert_array_equal(z['T'],T)
    n = 1+len(z['actions'])
    if n not in (1,2) or any(len(z[k])!=n for k in ('observed','rgb','depth')) or len(z['servo_ticks']):
        raise ValueError('Unexpected feedback schedule')
    pose = estimate(z['rgb'][0],z['depth'][0],K,T,cells,tabletop=True)
    np.testing.assert_allclose(pose,z['observed'][0],rtol=0.,atol=1.e-6)
    decision = stress.plan(pose,z['goal'],1,models,cells,mode,[])
    record = logged.copy()
    if not 0.<record.pop('planning_ms')<np.inf:
        raise ValueError('Invalid wall time')
    compare(decision,record,'stress opener')
    command = np.asarray(decision['commands']).reshape(-1,5)
    np.testing.assert_allclose(command,z['actions'],rtol=0.,atol=1.e-6)
    if n==1:
        return dict(issued=False)
    after = estimate(z['rgb'][1],z['depth'][1],K,T,cells,tabletop=True)
    np.testing.assert_allclose(after,z['observed'][1],rtol=0.,atol=1.e-6,equal_nan=True)
    gap = nominal_gap(pose,cells,command[0])
    change = decision.get('clearance',{})
    if mode=='guarded' and (gap<8.-1.e-6 or abs(change['after_mm']-gap)>1.e-6):
        raise ValueError('Guarded action is inconsistent with its scan')
    return dict(issued=True,modified=change.get('modified',False),command_mm=gap,
                original=change.get('original',command[0].tolist()),action=command[0].tolist())


def progress(z):
    xy = z['state'][:,:,:2].astype(float)
    start,end = 1000*np.linalg.norm(xy[[0,-1],0]-z['goal'],axis=1)
    peak = 1000*np.linalg.norm(xy[:,1:]-xy[:1,1:],axis=2).max()
    return dict(start_mm=float(start),end_mm=float(end),progress_mm=float(start-end),
                peak_neighbor_mm=float(peak))


def trial(folder,i,mode,reset,meta,scan,models):
    stem = folder/f'{mode}-{i:03d}'
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = dict(data)
    if ([log[k] for k in ('split','case','mode')]!=[meta['split'],i,mode]
            or len(log['plans'])!=1 or log['planner_ticks']!=[0]
            or log['status']!=('budget' if len(z['actions']) else 'planner stop')):
        raise ValueError('Unexpected stress trial')
    initial,goal,props = reset
    np.testing.assert_array_equal(z['goal'],goal)
    result = replay(z,scan,mode,models,log['plans'][0])
    np.testing.assert_array_equal(z['initial'],initial)
    _physical_readback(meta,log['properties'],props)
    _evidence(z,log)
    if result['issued']:
        result.update(measured(z,v60.arm_layout(meta['split'])),**progress(z))
        np.testing.assert_allclose([result['hand_Ns']],log['hand_impulse_Ns'],rtol=0.,atol=1.e-7)
        result['neighbor_contact'] = bool((z['paddle'][:,1:]>THRESHOLDS['contact_ns']).any())
        result['push_contact'] = bool((z['paddle'][z['phase']==2,0]>THRESHOLDS['contact_ns']).any())
    return result,{k:z[k][0] for k in ('observed','state','tcp','q')}


def verify_reset(a,b):
    """Compare realized reset poses, allowing for tiny settling differences."""
    mm,deg = _pose_error(a['state'][:,:7],b['state'][:,:7]).max(axis=0)
    tip = 1000*np.linalg.norm(a['tcp']-b['tcp'])
    vision_mm,vision_deg = _pose_error(a['observed'],b['observed']).max(axis=0)
    if mm>.1 or deg>.1 or tip>.1 or np.max(np.abs(a['q']-b['q']))>.001:
        raise ValueError('Realized resets do not match')
    return dict(max_mm=float(mm),max_deg=float(deg),tcp_mm=float(tip),
                vision_mm=float(vision_mm),vision_deg=float(vision_deg))


def summary(cases):
    pairs = [c for c in cases if all(c[m]['issued'] for m in stress.MODES)]
    gained = [c['guarded']['progress_mm']-c['plain']['progress_mm'] for c in pairs]
    result = dict(layouts=len(cases),paired_issued=len(pairs),
                  earlier_contact_avoided=sum(c['plain']['early'] and not c['guarded']['early'] for c in pairs),
                  earlier_contact_introduced=sum(c['guarded']['early'] and not c['plain']['early'] for c in pairs),
                  greater_progress=sum(x>0. for x in gained),
                  median_progress_gain_mm=float(np.median(gained)) if gained else None,
                  max_reset={k:max(c['reset'][k] for c in cases) for k in cases[0]['reset']})
    fields = ('command_mm','near_mm','min_mm','target_Ns','shift_mm','progress_mm','peak_neighbor_mm')
    for m in stress.MODES:
        rows = [c[m] for c in cases if c[m]['issued']]
        counts = {k:sum(r[k] for r in rows) for k in
                  ('modified','early','descent','target_contact','push_contact','neighbor_contact')}
        counts.update(short=sum(r['shift_mm']<THRESHOLDS['short_mm'] for r in rows),
                      high=sum(r['target_Ns']>=THRESHOLDS['high_ns'] for r in rows))
        samples = {k:[r[k] for r in rows if r[k] is not None] for k in fields}
        spans = {k:np.percentile(v,[0,50,100]).tolist() if v else None for k,v in samples.items()}
        result[m] = dict(issued=len(rows),**counts,min_median_max=spans)
    return result


def audit(root,publish=False):
    from budget_lab import planner

    path = root/'scores.json'
    if publish and path.exists():
        raise FileExistsError(path)
    expected = selection()
    models = planner.load_models()
    _,spec,generate = v60.protocol('paired')
    cases,sources = [],{}
    for s,ids in stress.CASES.items():
        folder = root/s
        meta = manifest(folder,s,spec[s])
        scan = _scan(folder/'scan.npz',meta['scan_sha256'])
        rows = generate(s)
        for i in ids:
            data = [trial(folder,i,m,rows[i],meta,scan,models) for m in stress.MODES]
            reset = verify_reset(data[0][1],data[1][1])
            first = next(m for j,m in stress.schedule(s) if j==i)
            cases.append(dict(split=s,case=i,first=first,reset=reset,plain=data[0][0],guarded=data[1][0]))
        sources.update({f'{s}/{p.name}':digest(p) for p in sorted(folder.iterdir())
                        if p.suffix in ('.npz','.json')})
    if [(c['split'],c['case']) for c in cases]!=expected:
        raise ValueError('Missing or reordered intervention')
    result = dict(source_selection_sha256=digest(v60.ROOT/'probe.json'),thresholds=THRESHOLDS,
                  summary=summary(cases),cases=cases,sources=sources)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V61 intervention')
    print(result['summary'])
    return result


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--publish',action='store_true')
    audit(**vars(p.parse_args()))
