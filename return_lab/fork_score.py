"""Audit the paired, single-intervention V47 Franka replays in physical units."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from horizon_lab.score_metrics import measurements, forecast
from object_lab.arm_score import _hand_impulses, _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import robot as v46, servo
from pose_lab.arm_score import _evidence, _pose_error
from pose_lab.audit import compare, read
from refine_lab.score import _servo
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import fork


POSITION_MM, ROTATION_DEG, GAIN_MM = 3., 5., 3.


def feedback(z, mode, script, scan):
    """Check camera registration, timing and causality of all requested offsets."""
    frames = _servo(z,mode,script,scan,select_servo=servo.select)
    i = 0
    for k,cmd in enumerate(z['actions']):
        policy = servo.select(mode,k,script[k])
        if policy is None:
            continue
        previous = np.zeros(2)
        pred = np.asarray(script[k]['predicted'][0])
        for offset in policy.schedule(cmd):
            previous = policy.feedback(z['servo_pose'][i],z['observed'][k],z['observed'][0],
                                       z['goal'],cmd,pred,offset,previous)
            np.testing.assert_allclose(z['servo_delta'][i],previous,atol=1.e-8,rtol=0.)
            i += 1
    if i != len(frames):
        raise ValueError('Servo replay length mismatch')
    return dict(frames=i, changed=sum(f['correction_mm'] > 1.e-6 for f in frames),
                max_correction_mm=max((f['correction_mm'] for f in frames),default=0.))


def verify(z, log, spec, mode, meta, scan, layout):
    """Only accept trajectories with the frozen script and fresh sensor evidence."""
    identity = (spec['split'],spec['case'],mode)
    if (log['split'],log['case'],log['mode']) != identity:
        raise ValueError('Fork identity mismatch')
    script = fork.script(spec,mode)
    n = len(z['actions'])
    if (not 0 <= n <= spec['push'] or log['plans'] != script[:n]
            or (n == spec['push'] and log['status'] != 'budget')
            or (n < spec['push'] and (log['status'] != 'lost pose' or np.isfinite(z['observed'][-1]).all()))):
        raise ValueError('Script, stop or intervention mismatch')
    commanded = np.asarray([p['commands'][0] for p in script[:n]]).reshape(-1,5)
    np.testing.assert_array_equal(z['actions'],commanded)
    np.testing.assert_array_equal(log['planner_ticks'],z['ticks'][:n])
    initial,goal,props = layout
    np.testing.assert_allclose(z['initial'],initial,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(z['goal'],goal,atol=1.e-7,rtol=0.)
    _physical_readback(meta,log['properties'],props)
    sensors = _evidence(z,log)
    np.testing.assert_allclose(_hand_impulses(z['ticks'],z['paddle']),log['hand_impulse_Ns'],
                               atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(z['state'][...,3:7],axis=2),1.,atol=1.e-5)
    if (_pose_error(z['state'][0,:,:7],initial) > [1.,1.]).any():
        raise ValueError('Reset deviates from its scheduled pose')
    np.testing.assert_array_equal(z['K'],scan[0])
    np.testing.assert_array_equal(z['T'],scan[1])
    if (len(z['rgb']) != n+1 or z['rgb'].shape != (*z['depth'].shape,3)
            or z['observed'].shape != (n+1,3,7) or not np.isfinite(z['observed'][:-1]).all()):
        raise ValueError('Incomplete decision observations')
    poses = np.stack([estimate(rgb,d,*scan,tabletop=True) for rgb,d in zip(z['rgb'],z['depth'])])
    np.testing.assert_allclose(poses,z['observed'],atol=1.e-6,rtol=0.,equal_nan=True)
    camera = feedback(z,mode,script,scan)
    physical,strokes = measurements(z)
    row = dict(completed=n == spec['push'],strokes=n,servo=camera,physics_ticks=physical['physics_ticks'],
               peak_mm=physical['peak_mm'],last_miss_mm=physical['final_mm'],sensors=sensors)
    if row['completed']:
        last = script[-1]
        predicted = np.asarray(last['predicted'][0])
        actual = z['state'][-1]
        before = strokes[-2]
        row.update(miss_mm=physical['final_mm'],joint_at_stop=physical['success'],
                   shortfall_mm=max(0.,-physical['longitudinal_mm']),
                   before_mm=before['miss_mm'],before_peak_mm=before['cumulative_peak_mm'],
                   progress_mm=before['miss_mm']-physical['final_mm'],
                   push_peak_mm=strokes[-1]['peak_mm'],
                   forecast=forecast(predicted,actual),
                   predicted_miss_mm=float(1000*np.linalg.norm(predicted[0,:2]-goal)),
                   predicted_push_peak_mm=last['horizon']['finalists'][0]['raw_peaks_mm'][0][0])
    return row


def prefix(a,b,k):
    """Compare physics and robot motion through the sample immediately before push k+1."""
    for field in ('actions','phase','ticks','servo_ticks'):
        if field not in a or field not in b:
            raise ValueError('Missing prefix evidence')
    np.testing.assert_array_equal(a['actions'][:k],b['actions'][:k])
    np.testing.assert_array_equal(a['ticks'][:k+1],b['ticks'][:k+1])
    end = int(a['ticks'][k])
    np.testing.assert_array_equal(a['phase'][:end],b['phase'][:end])
    cameras = [z['servo_ticks'][z['servo_ticks'] < end] for z in (a,b)]
    np.testing.assert_array_equal(*cameras)
    s = slice(0,end+1)
    x,y = a['state'][s,:,:7],b['state'][s,:,:7]
    track = _pose_error(x,y)
    start = _pose_error(x[-1],y[-1])
    valid = bool(np.all(start <= [POSITION_MM,ROTATION_DEG]))
    tcp = 1000.*np.linalg.norm(a['tcp'][s]-b['tcp'][s],axis=1)
    joints = np.abs(a['q'][s,:7]-b['q'][s,:7])
    hand = [float(z['paddle'][:end].sum(dtype=np.float64)) for z in (a,b)]
    return dict(close=valid, ticks=end, camera_updates=len(cameras[0]),
                branch_xyz_mm=float(start[:,0].max()), branch_deg=float(start[:,1].max()),
                target_xyz_mm=float(start[0,0]),track_xyz_mm=float(track[:,0].max()),
                track_deg=float(track[:,1].max()),tcp_mm=float(tcp.max()),
                joint_rad=float(joints.max()),hand_impulse_difference_Ns=abs(hand[0]-hand[1]))


def contrast(a,b,matched):
    """Positive gain means the alternative ended closer. Keep all drift breaches visible."""
    gain = a['miss_mm']-b['miss_mm']
    predicted = a['predicted_miss_mm']-b['predicted_miss_mm']
    eligible = matched and max(a['before_peak_mm'],b['before_peak_mm']) <= 20.
    return dict(comparable=eligible, gain_mm=gain,predicted_gain_mm=predicted,
                progress_gain_mm=b['progress_mm']-a['progress_mm'],
                shortfall_reduction_mm=a['shortfall_mm']-b['shortfall_mm'],
                added_peak_mm=b['peak_mm']-a['peak_mm'],
                new_breach=a['peak_mm'] <= 20. < b['peak_mm'],
                avoided_breach=b['peak_mm'] <= 20. < a['peak_mm'],
                clear_gain=eligible and gain >= GAIN_MM and b['peak_mm'] <= 20.,
                clear_regression=eligible and gain <= -GAIN_MM,
                predicted_direction_correct=(predicted*gain > 0. if abs(gain) >= GAIN_MM
                                             and eligible and predicted != 0. else None))


def pair(src,spec,meta,scan,layout):
    case,split = spec['case'],spec['split']
    arrays,rows = {},{}
    for mode in fork.MODES:
        stem = src/f'{mode}-{case:03d}'
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            arrays[mode] = dict(z)
        rows[mode] = verify(arrays[mode],read(stem.with_suffix('.json')),spec,mode,meta,scan,layout)
    result = dict(**spec,**rows,comparison=None)
    if not all(row['completed'] for row in rows.values()):
        return result
    k = spec['push']-1
    a,b = (arrays[mode] for mode in fork.MODES)
    with np.load(fork.source(split,case,'npz'),allow_pickle=False) as old:
        source = {key:old[key] for key in ('actions','ticks','phase','servo_ticks','state','tcp','q','paddle')}
    checks = dict(pair=prefix(a,b,k),original_vs_archive=prefix(a,source,k),
                  alternative_vs_archive=prefix(b,source,k))
    end = source['state'][source['ticks'][k+1],:,:7]
    err = _pose_error(a['state'][-1,:,:7],end)
    same = all(check['close'] for check in checks.values())
    result.update(prefix=checks,original_repeat_xyz_mm=float(err[0,0]),original_repeat_deg=float(err[0,1]),
                  comparison=contrast(rows['original'],rows['alternative'],same))
    return result


def cohort(root,split):
    src = root/split
    specs = fork.select(split)
    meta = read(src/'manifest.json')
    expected = fork.manifest(split,specs)
    compare(expected,read(src/'schedule.json'),'pre-execution schedule')
    compare(expected,{k:meta[k] for k in expected},'fork manifest')
    if not meta.get('isaac'):
        raise ValueError('Missing Isaac Sim version')
    scan = _scan(src/'scan.npz',meta['scan_sha256'])
    layouts = v46.protocol('paired')[2](split)
    return [pair(src,spec,meta,scan,layouts[spec['case']]) for spec in specs]


def summarize(cases):
    complete = [r for r in cases if r['comparison'] is not None]
    valid = [r for r in complete if r['comparison']['comparable']]
    def stats(rows,key):
        return float(np.mean([r[key] for r in rows])) if rows else None
    gains = [r['comparison'] for r in valid]
    modes = {}
    for m in fork.MODES:
        rows = [r[m] for r in complete]
        modes[m] = dict(mean_miss_mm=stats(rows,'miss_mm'),mean_peak_mm=stats(rows,'peak_mm'),
                        joint_at_stop=sum(r['joint_at_stop'] for r in rows),
                        breaches=sum(r['peak_mm'] > 20. for r in rows),
                        forecast_xy_mm=stats([r['forecast'] for r in rows],'target_error_mm'),
                        forecast_deg=stats([r['forecast'] for r in rows],'target_error_deg'))
    return dict(scheduled=len(cases),complete=len(complete),comparable=len(valid),
                executed=sum(r[m]['completed'] for r in cases for m in fork.MODES),
                servo_updates=sum(r[m]['servo']['frames'] for r in cases for m in fork.MODES),
                physics_ticks=sum(r[m]['physics_ticks'] for r in cases for m in fork.MODES),
                max_pair_xyz_mm=max((r['prefix']['pair']['branch_xyz_mm'] for r in complete),default=None),
                max_pair_deg=max((r['prefix']['pair']['branch_deg'] for r in complete),default=None),
                max_repeat_xyz_mm=max((r['original_repeat_xyz_mm'] for r in complete),default=None),
                clear_gains=sum(c['clear_gain'] for c in gains),
                clear_regressions=sum(c['clear_regression'] for c in gains),
                new_breaches=sum(c['new_breach'] for c in gains),
                avoided_breaches=sum(c['avoided_breach'] for c in gains),
                mean_gain_mm=stats(gains,'gain_mm'),mean_predicted_gain_mm=stats(gains,'predicted_gain_mm'),
                mean_added_peak_mm=stats(gains,'added_peak_mm'),**modes)


def sources(root):
    return {p.relative_to(root).as_posix():digest(p) for split in fork.SPLITS
            for p in sorted((root/split).glob('*')) if p.suffix in ('.json','.npz')}


def audit(root,publish=False):
    dst = root/'scores.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    hashes = sources(root)
    if not publish:
        compare(hashes,read(dst)['sources'],'fork sources')
    cases = [r for split in fork.SPLITS for r in cohort(root,split)]
    if len({(r['split'],r['case']) for r in cases}) != 2*fork.LAYOUTS or hashes != sources(root):
        raise ValueError('Incomplete or changing fork study')
    report = dict(summary=summarize(cases),cases=cases,sources=hashes,
                  thresholds=dict(position_mm=POSITION_MM,rotation_deg=ROTATION_DEG,gain_mm=GAIN_MM))
    if publish:
        save(dst,report)
    else:
        compare(report,read(dst),'fork audit')
    return report['summary']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.publish),indent=2,allow_nan=False))
