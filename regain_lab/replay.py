"""Regenerate V176 plans and visual corrections from both RGB-D streams on CUDA."""
from argparse import ArgumentParser
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from descent_lab.score_replay import check, total
from fidelity_lab.native import Verifier
from focus_lab.score_replay import descend
from focus_lab.score_trace import fingerprint, load, reconstruct, schedule
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from .records import sources
from unified_lab.arm_score import _scan
from . import robot
from pulse_lab.stop import verify_path


CONTINUOUS = frozenset(('stop_peak_mm','stop_rate_mm_tick','stop_distance_mm','stop_trim_mm','forecast_mm','drift_mm','trim_mm','cross_error_mm','side_gain',
                        'lateral_mm','early_trim_mm','runout_mm','early_peak_mm','base_trim_mm',
                        'axes_forward_mm','axes_left_mm','axes_error_forward_mm','axes_error_left_mm',
                        'axes_gain_mm','rebuild_mm','shadow_drift_mm','joint_scale','vision_sigma_mm','vision_shift_mm','predicted_gap_mm','predicted_side_mm',
                        'joint_forward_mm','joint_left_mm','joint_gain_mm'))


def close(a,b):
    if isinstance(a,dict):
        return type(b) is dict and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return type(b) is list and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return type(b) is float and isfinite(b) and isclose(a,b,abs_tol=1.e-5,rel_tol=0.)
    return type(a) is type(b) and a==b


def event_match(events,recorded,label):
    """Discrete decisions and missing observations must agree exactly."""
    if not isinstance(recorded,list) or len(events)!=len(recorded):
        raise ValueError('Changed event count at '+label)
    for j,(expected,actual) in enumerate(zip(events,recorded,strict=True)):
        if not isinstance(actual,dict) or expected.keys()!=actual.keys():
            raise ValueError('Changed event fields at '+label)
        for key,a in expected.items():
            b = actual[key]
            if key=='runout173':
                ok = close(a,b)
            elif key in CONTINUOUS and a is not None:
                ok = (type(b) in (int,float) and isfinite(b) and
                      isclose(a,b,abs_tol=1.e-5,rel_tol=0.))
            else:
                ok = type(a) is type(b) and a==b
            if not ok:
                raise ValueError(f'Changed event at {label}[{j}].{key}')


def episode(z,log,models,scan,controller):
    """Use the V144 sensor and descent replay with V176 event fields and paired repeats."""
    mode = 'full' if log['mode']=='twin' else log['mode']
    label = f"{log['split']}.{log['case']}.{log['mode']}"
    if (len(log['events'])!=len(z['actions']) or len(z['actions'])+1!=len(z['ticks'])
            or len(log['plans'])!=len(log['planner_ticks'])
            or len(z['servo_ticks'])!=len(z['servo_delta'])):
        raise ValueError('Missing action or exposure at '+label)
    poses,pre,servo,metrics = reconstruct(z,mode,scan)
    history,last = [],None
    index = hover = calls = 0
    for k in range(robot.BUDGET+1):
        current = poses[k]
        if k:
            lo,hi = z['ticks'][k-1:k+1]
            impulse = float(z['paddle'][lo:hi].sum(dtype=float))
            history.append((poses[k-1],command,current,impulse))
        if k==robot.BUDGET or not np.isfinite(current).all():
            break
        if k>=len(log['plans']) or log['planner_ticks'][k]!=z['ticks'][k]:
            raise ValueError('Missing or mistimed plan at '+label)
        args = (current.copy(),z['goal'].copy(),robot.BUDGET-k,models,scan[2],mode,list(history))
        predicted = controller.plan(*args,last_event=last)
        hover = descend(z,hover,predicted,args,pre,controller)
        logged = dict(log['plans'][k])
        logged.pop('planning_ms')
        check(predicted,logged,f'{label}.{k}')
        calls += 1
        if not predicted['commands']:
            break
        if k>=len(z['actions']):
            raise ValueError('Replay produced an extra action at '+label)
        command = np.asarray(predicted['commands'][0])
        np.testing.assert_allclose(command,z['actions'][k],atol=1.e-7,rtol=0.,equal_nan=False)
        policy = controller.select_servo(mode,k,predicted)
        if policy is not None:
            target = np.asarray(predicted['predicted'][0])
            desired = np.zeros(2)
            for local,tick in schedule(z,k,command,policy):
                if index>=len(servo) or tick!=z['servo_ticks'][index]:
                    raise ValueError('Misplaced RGB-D sample at '+label)
                desired = policy.feedback(servo[index],current,poses[0],z['goal'],command,
                                          target,local,desired)
                np.testing.assert_allclose(desired,z['servo_delta'][index],atol=1.e-8,
                                           rtol=0.,equal_nan=False,err_msg=f'{label}.{k}.{local}')
                index += 1
        events = getattr(policy,'events',[])
        event_match(events,log['events'][k],f'{label}.{k}')
        last = events[-1] if events else None
    verify_path(z,log)
    aux = sum(r['requested'] for channel in ('pre','servo') for r in metrics[channel])
    if (calls!=len(log['plans']) or hover!=len(pre) or index!=len(servo)
            or len(history)!=len(z['actions']) or aux!=len(z['aux_ticks'])):
        raise ValueError('Incomplete sensor replay at '+label)
    return dict(trials=1,decisions=calls,servo_updates=index,preflight_updates=hover,
                physics_ticks=len(z['phase']),strokes=len(history),aux_views=aux)


def roster(meta,block,split,*,partial=False):
    modes,splits,_ = robot.protocol(block)
    n = splits[split][1]
    if partial:
        n = min(n,len(meta['recordings'])//len(modes))
    if block=='deploy':
        entries = [(i,(r['chosen'],)) for i,r in enumerate(meta['route'])]
        if len(entries)!=n or any(group[0] not in robot.PAIR for _,group in entries):
            raise ValueError('Wrong deployment modes')
    else:
        entries = [(i,robot.order(modes,split,i)) for i in range(n)]
    expected = [f'{mode}-{i:03d}' for i,group in entries for mode in group]
    if (not n or meta['block']!=block or meta['split']!=split or tuple(meta['modes'])!=modes
            or meta['recordings']!=expected):
        raise ValueError(f'Incomplete or reordered recordings in {block}/{split}')
    return entries


def panel(src,block,split,models,controller,partial):
    if (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip()!='OK':
        raise ValueError('Unfinished split '+str(src))
    meta = read(src/'manifest.json')
    cases = roster(meta,block,split,partial=partial)
    scan = _scan(src/'scan.npz',meta['scan_sha256'])
    rows = []
    for i,modes in cases:
        probes = set()
        for mode in modes:
            z,log = load(src/f'{mode}-{i:03d}',(split,i,mode))
            probes.add(fingerprint(z))
            rows.append(episode(z,log,models,scan,controller))
        if len(probes)!=1:
            raise ValueError(f'Changed initial probe at {block}/{split}/{i}')
    counts = total(rows)
    print(f'{block}/{split} checked {counts}',flush=True)
    return counts


def replay(root,*,workers=1,publish=False,block=None,split=None):
    from . import planner
    root = Path(root)
    single = block is not None
    if workers<1 or (single and (publish or split not in robot.FAMILIES)) or (not single and split):
        raise ValueError('Use a complete panel to publish or select both block and split')
    path = root/'scores/replay.json'
    if single:
        src = root if (root/'scan.npz').is_file() else root/block/split
        jobs = [(src,block,split)]
    else:
        if publish and path.exists():
            raise FileExistsError(path)
        raw = read(root/'scores/sources.json')
        compare(sources(root),raw,'recordings before replay')
        jobs = [(root/b/s,b,s) for b in (*robot.QUALIFY,*robot.BLOCKS,*robot.DEPLOY) for s in robot.FAMILIES]
    models = planner.load_models(robot.MODEL)
    if models[2]['sweep'].device!='cuda' or models[2]['narrow148'].device!='cuda':
        raise RuntimeError('Use CUDA to replay both planning screens')
    engine = Verifier(V33_WEIGHTS,workers=workers)
    models[2]['engine'] = engine
    try:
        parts = {b+'/'+s:panel(src,b,s,models,planner,single) for src,b,s in jobs}
    finally:
        engine.close()
    report = dict(total=total(list(parts.values())),blocks=parts)
    if not single:
        expected = sum(n*len(modes)*len(robot.FAMILIES) for _,n,modes in {**robot.QUALIFY,**robot.BLOCKS,**robot.DEPLOY}.values())
        if report['total']['trials']!=expected:
            raise ValueError('Wrong replay coverage')
        compare(sources(root),raw,'recordings after replay')
        if publish:
            save(path,report)
        else:
            compare(report,read(path),'V176 sensor replay')
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=(*robot.BLOCKS,'smoke','gate','deploy'))
    cli.add_argument('--split',choices=robot.FAMILIES)
    cli.add_argument('--workers',type=int,default=1)
    cli.add_argument('--publish',action='store_true')
    print(replay(**vars(cli.parse_args())))
