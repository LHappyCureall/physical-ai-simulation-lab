"""Check V61 on archived V60 RGB-D observations and newly executed V64 pairs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from budget_lab.probe_audit import THRESHOLDS,gaps,tool_frame
from continual_lab.score_report import discordant
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from recursive_lab.robot import V22_WEIGHTS
from spatial_lab.model import load
from unified_lab.arm_score import _scan
from . import probe,robot
from .score_protocol import BASELINE,roster


def nominal_gap(observed,layout,command):
    """Independent polygon projection, using yaw as in the controller."""
    r = Rotation.from_quat(observed[:,3:]).as_matrix()
    yaw = np.arctan2(r[:,1,0],r[:,0,0])
    upright = np.column_stack((observed[:,:3],Rotation.from_euler('z',yaw).as_quat()))
    tip = np.array([[*command[:2],.116]])
    down = np.diag([1.,-1.,-1.])[None]
    return min(float(gaps(s[None],cells,tip,down)[0][0]) for s,cells in zip(upright,layout))


def measured(z,layout):
    """Use joint telemetry and full 3D projections through the last pre-contact state."""
    end = int(z['ticks'][1])
    phase = z['phase'][:end]
    j = z['paddle'][:end].astype(float)
    if (float(z['hz'])!=240. or not np.array_equal(np.unique(phase),np.arange(6))
            or (np.diff(phase.astype(int))<0).any() or j.shape!=(end,3) or (j<0.).any()
            or not np.isfinite(j).all()):
        raise ValueError('Inconsistent first push')
    first = np.flatnonzero((j>THRESHOLDS['contact_ns']).any(1))
    start,push = [int(np.flatnonzero(phase==i)[0]) for i in (1,2)]
    stop = min(push,int(first[0])) if len(first) else push
    section = slice(min(start,stop),stop+1)
    tcp = z['tcp'][section].astype(float)
    xy,rotation = tool_frame(z['q'][section])
    tcp_error = float(1000*np.linalg.norm(tcp-xy,axis=1).max())
    if tcp_error>.25:
        raise ValueError('Reconstructed paddle center differs from measured TCP')
    poses = z['state'][:end+1,:,:7].astype(float)
    projected = [gaps(poses[section,i],cells,tcp,rotation) for i,cells in enumerate(layout)]
    margin,dz = map(np.asarray,zip(*projected))
    near = margin[dz<=THRESHOLDS['near_mm']]
    contacts = j>THRESHOLDS['contact_ns']
    return dict(min_mm=float(margin.min()),near_mm=float(near.min()) if len(near) else None,
                early=bool(contacts[phase<2].any()),descent=bool(contacts[phase==1].any()),
                first_tick=int(first[0]) if len(first) else None,
                target_contact=bool(contacts[:,0].any()),target_Ns=float(j[:,0].sum()),
                descent_Ns=float(j[phase==1].sum()),hand_Ns=float(j.sum()),
                tcp_error_mm=tcp_error,push_start_height_mm=float(1000*z['tcp'][push,2]),
                shift_mm=float(1000*np.linalg.norm(poses[-1,0,:2]-poses[0,0,:2])))


def trial(folder,split,i,mode,scan,cells,nominal,weights):
    """Read no simulator state for planning. Physical evidence is only read after screening."""
    stem = folder/f'{mode}-{i:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['split'],log['case'],log['mode'])!=(split,i,mode):
        raise ValueError('Mismatched recording')
    plan = log['plans'][0]
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        s,g = z['observed'][0],z['goal']
        np.testing.assert_allclose(g,nominal[1],rtol=0.,atol=1.e-7)
        if weights is not None:
            # On V60 only, ask which proposed opening actions the new rule would change.
            revised = probe.safe_probe(plan,s,g,scan,weights)
            guard = revised['clearance']
            proposal = revised['commands']
        else:
            guard = plan.get('clearance')
            if bool(guard)!=(mode=='full'):
                raise ValueError('Wrong physical probe policy')
            proposal = plan['commands']
        if guard is not None:
            before = nominal_gap(s,scan,guard['original'])
            if (abs(before-guard['before_mm'])>1.e-6 or guard['margin_mm']!=8.
                    or guard['accepted']!=bool(proposal)):
                raise ValueError('Inconsistent RGB-D opening')
            if proposal:
                after = nominal_gap(s,scan,proposal[0])
                if (abs(after-guard['after_mm'])>1.e-6 or after<guard['margin_mm']-1.e-7
                        or guard['modified']!=(proposal[0]!=guard['original'])):
                    raise ValueError('Inconsistent re-screened command')
        else:
            before = after = nominal_gap(s,scan,proposal[0])
        record = dict(guarded=guard is not None,modified=bool(guard and guard['modified']),
                      before_mm=before,after_mm=after if proposal else None,
                      accepted=bool(proposal),issued=bool(plan['commands']))
        np.testing.assert_allclose(z['initial'],nominal[0],rtol=0.,atol=1.e-7)
        if record['issued']:
            np.testing.assert_array_equal(z['actions'][0],plan['commands'][0])
            record.update(measured(z,cells))
            np.testing.assert_allclose(record['hand_Ns'],log['hand_impulse_Ns'][0],rtol=0.,atol=1.e-7)
        xy = z['state'][:,:,:2].astype(float)
        record['success'] = bool(np.linalg.norm(xy[-1,0]-g)<=.010 and
                                 np.linalg.norm(xy[:,1:]-xy[:1,1:],axis=-1).max()<=.020)
    record['sha256'] = {s:digest(stem.with_suffix('.'+s)) for s in ('json','npz')}
    return record


def summarize(rows):
    def span(key,group):
        v = [r[key] for r in group if r[key] is not None]
        return np.percentile(v,[0,50,100]).tolist() if v else None

    def stats(group):
        done = [r for r in group if r['issued']]
        return dict(trials=len(group),issued=len(done),accepted=sum(r['accepted'] for r in group),
                    changed=sum(r['modified'] for r in group),early=sum(r['early'] for r in done),
                    descent=sum(r['descent'] for r in done),touch=sum(r['target_contact'] for r in done),
                    short=sum(r['shift_mm']<THRESHOLDS['short_mm'] for r in done),
                    high=sum(r['target_Ns']>=THRESHOLDS['high_ns'] for r in done),
                    overlap=sum(r['min_mm']<=0. for r in done),
                    near_overlap=sum(r['near_mm'] is not None and r['near_mm']<=0. for r in done),
                    gaps={k:span(k,group) for k in ('before_mm','after_mm')},
                    physical={k:span(k,done) for k in ('min_mm','near_mm','shift_mm',
                                                      'target_Ns','tcp_error_mm','push_start_height_mm')})
    result = {m:stats([q[m] for q in rows]) for m in BASELINE}
    issued = [row for row in rows if all(row[m]['issued'] for m in BASELINE)]
    result['paired_issued'] = len(issued)
    avoided,p = discordant(*[[not q[m]['early'] for q in issued] for m in BASELINE])
    result['early'] = dict(prevented=avoided['gained'],introduced=avoided['lost'],
                           both=avoided['neither'],neither=avoided['both'],exact_p=p)
    return result


def study(root,bench,weights=None):
    modes,spec,generate = bench.protocol('paired')
    if tuple(modes)!=BASELINE or tuple(spec)!=robot.FAMILIES:
        raise ValueError('Unexpected probe comparison')
    rows = []
    cohorts = {}
    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(folder/'manifest.json')
        jobs = generate(s)
        names = [f'{m}-{i:03d}' for i in range(len(jobs)) for m in modes]
        if (meta['recordings']!=names or meta['block']!='paired' or meta['split']!=s
                or meta['hz']!=240 or meta['seed']!=spec[s][0]):
            raise ValueError('Missing or reordered trials')
        scan = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
        cells = bench.arm_layout(s)
        group = [dict(split=s,case=i,**{m:trial(folder,s,i,m,scan,cells,row,weights) for m in modes})
                 for i,row in enumerate(jobs)]
        cohorts[s] = summarize(group)
        rows.extend(group)
    if [(q['split'],q['case']) for q in rows]!=roster('paired'):
        raise ValueError('Expected all 108 layouts')
    return dict(overall=summarize(rows),cohorts=cohorts,cases=rows)


def audit(root,publish=False):
    path = root/'probe.json'
    if publish and path.exists():
        raise FileExistsError(path)
    previous = study(robot.v60.ROOT,robot.v60,load(V22_WEIGHTS))
    current = study(root,robot)
    result = dict(margin_mm=1000*probe.MARGIN,thresholds=THRESHOLDS,model=digest(V22_WEIGHTS),
                  v60_rescreen=previous,v64_measured=current)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'descent audit')
    print(current['overall'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
