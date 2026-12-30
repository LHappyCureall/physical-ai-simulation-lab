"""Score the restored Franka trials from measured 240 Hz traces, before reading spin forecasts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np

from brake_lab.utility import charge
from focus_lab.score_trace import load,physical,fingerprint
from object_lab.score import save
from pose_lab.audit import read,compare
from refine_lab.score import sources
from unified_lab.arm_score import _scan
from . import robot
from .freeze import snapshot
from .reset import verify


def outcome(state,goal):
    xyz = state[:,:,:3].astype(float)
    residual = (goal-xyz[-1,0,:2])*1000.
    final = float(np.linalg.norm(residual))
    along = goal-xyz[0,0,:2]
    along /= np.linalg.norm(along)
    lat = float(residual@np.array([-along[1],along[0]]))
    gap = float(residual@along)
    drift = 1000*np.linalg.norm(xyz[:,1:,:2]-xyz[0,1:,:2],axis=-1).max(axis=1)
    ticks = np.flatnonzero(drift>20.)
    success = bool(final<=10. and not len(ticks))
    kind = ('pass' if success else 'breach' if len(ticks) else 'lateral' if abs(lat)>abs(gap)
            else 'short' if gap>0. else 'long')
    return dict(success=success,breach=bool(len(ticks)),final_mm=final,peak_mm=float(drift.max()),
                gap_mm=gap,side_mm=lat,failure=kind,first_breach=int(ticks[0]) if len(ticks) else None)


def inspect(p,k,mode):
    review = p.get('descent128',{})
    h = p.get('horizon',{})
    budget = h.get('budget148') or h.get('rescue',{}).get('primary',{}).get('budget148')
    if budget and (budget['device']!='cuda' or budget['lanes'] not in (3,5)
                   or budget['lanes']*budget['width']!=budget['screen_cells']):
        raise ValueError('Unexpected screen')
    issued = len(p['commands'])
    angular = None
    changed = None
    if review:
        rows = review['rows']
        valid = [i for i,r in enumerate(rows) if r and not r['blocked']]
        selected = min(valid,key=lambda i:rows[i]['total_m'],default=None)
        if selected!=review['proposed']:
            raise ValueError('Mismatched proposal')
        if valid and mode not in ('v144','norl'):
            def ablated(i):
                r = rows[i]
                return r['total_m']-r['rl_m']+charge(r['rl'],True)
            changed = selected!=min(valid,key=ablated)
        if issued:
            if review['selected'] not in valid:
                raise ValueError('Issued a blocked candidate')
            row = rows[review['selected']]
            angular = dict(radius_deg=row['radius'],tail_prob=row['prob'])
    if issued and angular is None:
        raise ValueError('Unreviewed push')
    return dict(stroke=k,queue_length=issued,angular=angular,budget=budget,rl_changed=changed)


def checkpoint(z,log):
    starts = {k[5:]:z[k] for k in z if k.startswith('snap_')}
    ends = {k[5:]:z[k] for k in z if k.startswith('read_')}
    err = verify(starts,ends)
    if err!=log['readback'] or any(err.values()):
        raise ValueError('Checkpoint mismatch')
    stop = int(z['ticks'][1])
    np.testing.assert_array_equal(starts['state'],z['state'][stop])
    np.testing.assert_array_equal(z['restored'],z['state'][stop])
    np.testing.assert_array_equal(z['drive'][-1],starts['drive'])
    if z['drive'].shape!=(stop,1,9) or not np.isfinite(z['drive']).all():
        raise ValueError('Incomplete drive tape')
    prefix = sha256(fingerprint(z).encode('ascii'))
    for q in (z['drive'],*[starts[k] for k in sorted(starts)]):
        prefix.update(q.tobytes())
    return prefix.hexdigest()


def trace_hash(z,keys):
    h = sha256()
    for k in keys:
        h.update(z[k].tobytes())
    return h.hexdigest()


def trial(folder,meta,scan,initial,split,i,mode):
    z,log = load(folder/f'{mode}-{i:03d}',(split,i,mode))
    physical(z,log,initial,meta,scan)
    prefix = checkpoint(z,log)
    events = log['events']
    if (len(events)!=len(z['actions']) or sum(map(len,events))!=len(z['servo_ticks'])
            or len(z['actions'])>5 or not log['shared_probe']):
        raise ValueError('Bad event clock')
    plans = log['plans']
    calls = [p['planning_ms'] for p in plans]
    if not all(0.<v<float('inf') for v in calls):
        raise ValueError('Nonpositive timing')
    searches = [inspect(p,k,mode) for k,p in enumerate(plans[1:],1)]
    if sum(bool(s['queue_length']) for s in searches)!=len(events)-1:
        raise ValueError('Command count mismatch')
    effects = []
    first = 0
    for k,stream in enumerate(events):
        ticks = z['servo_ticks'][first:first+len(stream)]
        first += len(stream)
        if any(t<z['ticks'][k] or t>=z['ticks'][k+1] for t in ticks):
            raise ValueError('Misplaced servo exposure')
        def onset(key):
            return next((int(t) for t,e in zip(ticks,stream) if abs(e.get(key,0.))>1.e-6),None)
        effects.append(dict(push=k+1,side=onset('lateral_mm'),early=onset('early_trim_mm'),
                            brake=onset('trim_mm'),alarm=onset('early_alarm')))
    return dict(**outcome(z['state'],z['goal']),profile=calls,probe=prefix,status=log['status'],
                ticks=len(z['phase']),effects=effects,searches=searches,
                physical=trace_hash(z,('state','tcp','q','contact','paddle')),
                camera=trace_hash(z,('rgb','depth','pre_rgb','pre_depth','servo_rgb','servo_depth',
                                     'aux_rgb','aux_depth')),commands=trace_hash(z,('actions','servo_delta')))


def panel(root,block,split,weights):
    modes,configs,generate = robot.protocol(block)
    seed,n,*_ = configs[split]
    folder = root/block/split
    meta = read(folder/'manifest.json')
    expected = [f'{m}-{i:03d}' for i in range(n) for m in robot.order(modes,split,i)]
    if (meta['seed']!=seed or meta['split']!=split or meta['block']!=block or tuple(meta['modes'])!=modes
            or meta['recordings']!=expected or meta['online']!=weights or meta['renders']!=6
            or meta['hz']!=240 or (folder/'complete.txt').read_text().strip()!='OK'
            or (folder/'failed.txt').exists()):
        raise ValueError('Incomplete, mismatched or reordered panel')
    scan = _scan(folder/'scan.npz',meta['scan_sha256'])
    rows = []
    for i,layout in enumerate(generate(split)):
        arms = {m:trial(folder,meta,scan,layout,split,i,m) for m in modes}
        if len({r['probe'] for r in arms.values()})!=1:
            raise ValueError('Unmatched probe')
        rows.append(dict(split=split,case=i,first=robot.order(modes,split,i)[0],**arms))
    return rows


def stats(rows):
    calls = np.asarray([v for r in rows for v in r['profile']])
    events = [e for r in rows for e in r['effects']]
    search = [s for r in rows for s in r['searches']]
    return dict(layouts=len(rows),successes=sum(r['success'] for r in rows),
                breaches=sum(r['breach'] for r in rows),calls=len(calls),slow=int((calls>=80.).sum()),
                p95_ms=float(np.percentile(calls,95)),median_ms=float(np.median(calls)),
                mean_side_mm=float(np.mean([abs(r['side_mm']) for r in rows])),
                missed={k:sum(r['failure']==k for r in rows) for k in ('lateral','short','long')},
                strokes=len(events),effects={k:sum(e[k] is not None for e in events)
                                            for k in ('side','early','brake','alarm')},
                reviewed=sum(s['rl_changed'] is not None for s in search),
                rl_changed=sum(bool(s['rl_changed']) for s in search),
                screens=sum(bool(s['budget']) for s in search),
                narrow=sum(s['budget'] is not None and s['budget']['lanes']==3 for s in search),
                truncated=sum(s['budget'] is not None and s['budget']['truncated'] for s in search),
                by_push={str(j+1):dict(calls=len(times),p95_ms=float(np.percentile(times,95)))
                         for j in range(5) if (times:=[r['profile'][j] for r in rows if len(r['profile'])>j])})


def summarize(cases,modes):
    result = {m:stats([r[m] for r in cases]) for m in modes}
    result['families'] = {key:{m:stats([r[m] for r in cases if r['split']==key]) for m in modes}
                          for key in robot.FAMILIES}
    result['changes'] = {}
    for mode in modes:
        if mode=='full':
            continue
        pairs = [(r[mode]['success'],r['full']['success']) for r in cases]
        result['changes'][mode] = dict(gained=sum(b and not a for a,b in pairs),
                                       lost=sum(a and not b for a,b in pairs),
                                       both=sum(a and b for a,b in pairs),
                                       neither=sum(not a and not b for a,b in pairs))
    if 'twin' in modes:
        result['repeat'] = {k:sum(r['full'][k]==r['twin'][k] for r in cases)
                            for k in ('camera','physical','commands','success')}
    if 'v144' in modes:
        from refine_lab.score_metrics import indices
        draws = indices(cases)
        d = np.array([int(r['full']['success'])-int(r['v144']['success']) for r in cases])
        result['gain_ci_pp'] = np.percentile(100*d[draws].mean(axis=1),[2.5,97.5]).tolist()
    return result


def score(root,publish=False,block=None):
    receipt = snapshot()
    compare(receipt,read(robot.ROOT/'freeze.json'),'frozen controller')
    output = root/'scores'
    if block and publish:
        raise ValueError('Cannot publish partial scores')
    original = sources(root)
    reports = {}
    probes = set()
    files = {}
    for b in ([block] if block else ['gate','paired','ablate']):
        modes = robot.protocol(b)[0]
        rows = []
        for split in robot.FAMILIES:
            rows.extend(panel(root,b,split,receipt['weights']))
        for row in rows:
            key = row['full']['probe']
            if key in probes:
                raise ValueError('Reused probe')
            probes.add(key)
        reports[b] = summarize(rows,modes)
        files[b] = dict(cases=rows,layouts=len(rows))
        print(b,{m:(reports[b][m]['successes'],reports[b][m]['breaches'],
                    round(reports[b][m]['p95_ms'],2)) for m in modes},flush=True)
    if not block:
        compare(sources(root),original,'captures during scoring')
        for key,data in dict(files,summary=reports,sources=original).items():
            path = output/f'{key}.json'
            if publish:
                output.mkdir(exist_ok=True)
                if path.exists():
                    raise FileExistsError(path)
                save(path,data)
            else:
                compare(data,read(path),key)
    return reports


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=('paired','gate','ablate'))
    cli.add_argument('--publish',action='store_true')
    score(**vars(cli.parse_args()))
