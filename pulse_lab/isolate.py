"""V169. Paired physical isolation of the forward cap with fixed archived feedback."""
from argparse import ArgumentParser
import os
from pathlib import Path
import numpy as np

from carry_lab import robot as old
from carry_lab.axes_fit import records,strokes
from carry_lab.rebuild import Tracker
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from pose_lab.protocol import path
from refine_lab.servo import ramp
from repeat_lab.score import outcome
from .stop import Envelope,HZ,Stop,reconstruct

ROOT = old.ROOT.parent/'pulse'/'isolate'
STATE = ('state','q','tcp')
TICK = ('phase','paddle','contact')
ARMS = ('original','limited')


def first_latch(meta,z):
    """Scan all eligible strokes, without access to success or simulator states."""
    index = 0
    for k,cmd,start,plan,frames in strokes(meta,z):
        ctrl,tracker = Stop(),Tracker()
        pred = np.asarray(plan['predicted'][0])
        for (tick,pose,prior,t),event in zip(frames,meta['events'][k],strict=True):
            row = dict(forecast_mm=event['forecast_mm'],trim_mm=0.)
            x = tracker.update(pose,start,cmd,pred,tick)
            ctrl.apply(pose,x,start,z['observed'][0],z['goal'],cmd,pred,tick,prior,
                       z['servo_delta'][index],row,{}, {},True)
            if ctrl.latched:
                return dict(case=meta['case'],push=k+1,onset=t)
            index += 1
    return None


def jobs(split):
    if split not in old.FAMILIES:
        raise ValueError('Unknown scene')
    work = []
    for meta,z in records('carry',{}):
        if split!=meta['split']:
            continue
        row = first_latch(meta,z)
        if row:
            checks = [p['descent128']['checks'] for p in meta['plans'][1:row['push']]]
            if any(len(c)!=1 or c[0]['retreat'] for c in checks):
                raise ValueError('Unsupported approach history')
            work.append(row)
    return work


def archive(split,case):
    stem = old.ROOT/'paired'/split/f'full-{case:03d}.npz'
    with np.load(stem,allow_pickle=False) as z:
        return {k:z[k] for k in z.files if k in (*STATE,*TICK,'actions','ticks','drive',
                'servo_ticks','servo_delta','goal','initial') or k.startswith('snap_')}


def play(bench,layout,z,job,limited):
    """Rebuild and physically execute the probe, prefix and one assigned stroke."""
    from pose_lab.arm import Trace,PARK,FLOOR,HEIGHT
    from repeat_lab.prefix import replay_probe
    n = int(z['ticks'][1])
    snap = {k[5:]:v for k,v in z.items() if k.startswith('snap_')}
    prefix = {k:z[k][:n+int(k in STATE)] for k in (*STATE,'contact','paddle','drive')}
    replay_probe(bench,*layout,snap,prefix,camera=True)
    trace = Trace(bench,False)
    f = trace.frames
    requests = dict(zip(z['servo_ticks'],z['servo_delta'],strict=True))
    targets = []
    for j in range(1,job['push']):
        cmd = z['actions'][j]
        trace.glide(np.r_[cmd[:2],PARK[2]],.55,'approach')
        trace.glide(np.r_[cmd[:2],FLOOR+HEIGHT/2],.30,'descend')
        env = Envelope(cmd)
        current = desired = np.zeros(2)
        end = int(HZ*cmd[4])
        for k in range(1,round(HZ*(cmd[4]+.16))+1):
            t = n+len(f['phase'])
            desired = requests.get(t,desired)
            current = ramp(current,desired,end-k+1)
            target = path(cmd,k/HZ)
            target[:2] += current
            actual,cut = env.advance(target,limited and t>=job['onset'])
            if t>=job['onset']:
                targets.append([t,*actual,cut])
            trace.step(actual,'push' if k<=end else 'lift')
        trace.glide(PARK,.7,'park')
        for _ in range(round(.2*HZ)):
            trace.step(PARK,'settle')
    return dict(targets=np.asarray(targets),**{k:np.asarray(f[k]) for k in STATE+TICK})


def verify(z,job,tape,limited):
    """Verify every original sample and every causal prefix, including intervention state."""
    n = int(z['ticks'][1])
    stop = int(z['ticks'][job['push']])
    onset = job['onset']
    until = onset if limited else stop
    for key in STATE+TICK:
        end = stop+int(key in STATE)
        expected = z[key][n:end]
        actual = tape[key]
        if actual.shape!=expected.shape or not np.isfinite(actual).all():
            raise ValueError('Damaged replay '+key)
        size = until-n+int(key in STATE)
        np.testing.assert_array_equal(actual[:size],expected[:size],err_msg=key)
    np.testing.assert_array_equal(tape['phase'],z['phase'][n:stop])
    j = job['push']-1
    a = int(z['ticks'][j])
    first = a+int(np.flatnonzero(z['phase'][a:stop]==2)[0])
    cmd = z['actions'][j]
    if not first<=onset<first+int(HZ*cmd[4]):
        raise ValueError('Mistimed intervention')
    requests = dict(zip(z['servo_ticks'],z['servo_delta'],strict=True))
    wanted = np.array(reconstruct(cmd,first,requests,onset))
    if not limited:
        axis = cmd[2:4]-cmd[:2]
        wanted[:,1:3] += .001*wanted[:,4:5]*(axis/np.linalg.norm(axis))
        wanted[:,4] = 0.
    np.testing.assert_allclose(tape['targets'],wanted,rtol=0.,atol=1.e-9)
    # Count all ticks including the original common probe and the subsequent park.
    states = np.concatenate((z['state'][:n],tape['state']))
    result = outcome(states,z['goal'])
    return dict(peak_mm=result['peak_mm'],breach=result['breach'],final_mm=result['final_mm'],
                first_breach=result['first_breach'],max_cut_mm=float(wanted[:,4].max()))


def order(case):
    return ARMS if case%2==0 else ARMS[::-1]


def run(args):
    from repeat_lab.arm import Bench,FLOOR,HEIGHT,view
    if args.studio or args.renders!=6 or digest(args.model)!=digest(old.MODEL):
        raise ValueError('Expected V112 checkpoint, six renders and no studio')
    split = args.split
    work = jobs(split)[:args.count]
    layouts = old.protocol('paired')[2](split)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = Bench(args.out,6,scan,old.arm_layout(split),layouts[0][2],False)
    view.install(bench)
    sha = bench.calibrate(scan)
    rows = []
    for job in work:
        i = job['case']
        z = archive(split,i)
        row = dict(**job,order=list(order(i)))
        for arm in order(i):
            tape = play(bench,layouts[i],z,job,arm=='limited')
            row[arm] = verify(z,job,tape,arm=='limited')
            np.savez_compressed(args.out/f'{arm}-{i:03d}.npz',**tape)
            print('[Stop]',split,i,arm,row[arm],flush=True)
        rows.append(row)
    save(args.out/'manifest.json',dict(split=split,hz=HZ,rows=rows,scan_sha256=sha,
         source=digest(old.ROOT/'scores/sources.json'),
         isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))


def summary(rows):
    metrics = {}
    for arm in ARMS:
        metrics[arm] = dict(breaches=sum(r[arm]['breach'] for r in rows),
                            **{k:float(np.mean([r[arm][k] for r in rows]))
                               for k in ('peak_mm','final_mm')})
    return dict(n=len(rows),**metrics,
                fewer=sum(r['original']['breach'] and not r['limited']['breach'] for r in rows),
                added=sum(r['limited']['breach'] and not r['original']['breach'] for r in rows),
                nearer=sum(r['limited']['final_mm']<r['original']['final_mm'] for r in rows))


def audit(root=ROOT,publish=False):
    files = {}
    rows = []
    for split in old.FAMILIES:
        folder = root/split
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete physical trials')
        path = folder/'manifest.json'
        meta = read(path)
        files[path.relative_to(root).as_posix()] = digest(path)
        if (meta['split']!=split or meta['hz']!=HZ or
                meta['source']!=digest(old.ROOT/'scores/sources.json')):
            raise ValueError('Mismatched simulator data')
        for job,r in zip(jobs(split),meta['rows'],strict=True):
            i = job['case']
            z = archive(split,i)
            row = dict(**job,order=list(order(i)))
            for arm in ARMS:
                path = folder/f'{arm}-{i:03d}.npz'
                files[path.relative_to(root).as_posix()] = digest(path)
                with np.load(path,allow_pickle=False) as f:
                    row[arm] = verify(z,job,dict(f),arm=='limited')
            compare(row,r,'isolation trial')
            rows.append(dict(split=split,**row))
    result = dict(rows=rows,counts=summary(rows),files=files)
    dest = root/'audit.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'physical isolation')
    print(result['counts'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
