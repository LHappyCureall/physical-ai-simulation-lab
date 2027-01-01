"""Paired one-stroke clock experiment. The archived approach must already be accepted."""
from argparse import ArgumentParser
import os
from pathlib import Path
import numpy as np
from carry_lab import robot as old
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import clock

DEST = clock.ROOT.parent/'images'


def schedule(split):
    rows = []
    for i in range(27):
        path = old.ROOT/'paired'/split/f'full-{i:03d}'
        log = read(path.with_suffix('.json'))
        if len(log['actions'])<2 or not any(e['extra_frame'] for e in log['events'][1]):
            continue
        p = log['plans'][1]
        checks = p['descent128']['checks']
        if len(checks)!=1 or checks[0]['retreat'] or p['commands'][0]!=log['actions'][1]:
            raise ValueError('Require a single accepted approach')
        rows.append((i,path,log))
    return rows


def order(split,j):
    return ('timed','mid') if (old.FAMILIES.index(split)+j)%2 else ('mid','timed')


def policy_for(plan,mode):
    from carry_lab.planner import select_servo
    policy = select_servo('full',1,plan)
    original = policy.schedule

    def retime(cmd):
        nominal = set(original(cmd))-policy.extra
        policy.extra = clock.allocate(nominal,policy.extra,cmd,plan)
        return sorted(nominal|policy.extra)
    if mode=='timed':
        policy.schedule = retime
    return policy


def run(args):
    from carry_lab import arm
    from carry_lab.impact import prefix
    from repeat_lab.prefix import replay_probe
    from focus_lab.arm import Active
    if args.studio or args.count or args.renders!=6 or digest(args.model)!=digest(old.MODEL):
        raise ValueError('Use full schedule and V112 model')
    split = args.split
    layouts = old.protocol('paired')[2](split)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    b = arm.Bench(args.out,6,scan,old.arm_layout(split),layouts[0][2],False)
    arm.view.install(b)
    sha = b.calibrate(scan)
    names = []
    for j,(i,path,log) in enumerate(schedule(split)):
        with np.load(path.with_suffix('.npz')) as raw:
            z = dict(raw)
        (f,_),snap = prefix(z)
        p = log['plans'][1]
        cmd = z['actions'][1]
        for mode in order(split,j):
            replay_probe(b,*layouts[i],snap,f,camera=True)
            trace = Active(b,False,'full')
            trace.frames['observed'] = [z['observed'][1]]
            ctrl = policy_for(p,mode)
            trace.controlled(cmd,z['observed'][1],z['observed'][0],z['goal'],
                             np.array(p['predicted'][0]),policy=ctrl)
            trace.finish()
            name = f'{mode}-{i:03d}'
            fields = ('q','tcp','state','paddle','phase','contact','servo_ticks','servo_pose',
                      'servo_delta','servo_rgb','servo_depth','aux_ticks','aux_rgb','aux_depth','aux_K','aux_T')
            np.savez_compressed(args.out/(name+'.npz'),**{k:np.asarray(trace.frames[k]) for k in fields})
            names.append(name)
            print('[Panda]',name,'images',len(ctrl.events),flush=True)
    save(args.out/'manifest.json',dict(names=names,split=split,scan=sha,isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
         weights=digest(clock.ROOT/'clock.npz')))


def check(data,z,log,mode):
    cmd = z['actions'][1]
    k = int(z['ticks'][1])
    forward = int(np.flatnonzero(data['phase']==2)[0])
    n = int(z['ticks'][2])-k
    if n!=len(data['phase']) or forward!=252:
        raise ValueError('Mismatched stroke clock')
    ctrl = policy_for(log['plans'][1],mode)
    times = ctrl.schedule(cmd)
    np.testing.assert_array_equal(data['servo_ticks'],np.array(times)+forward)
    m = forward+min(48,min(times))
    for key in ('state','q','tcp','paddle','phase','contact'):
        count = m+int(key in ('state','q','tcp'))
        np.testing.assert_array_equal(data[key][:count],z[key][k:k+count],err_msg=key)
        if not np.isfinite(data[key]).all():
            raise ValueError('Invalid physics')
    previous = np.zeros(2)
    for t,pose,delta in zip(times,data['servo_pose'],data['servo_delta'],strict=True):
        previous = ctrl.feedback(pose,z['observed'][1],z['observed'][0],z['goal'],cmd,
                                 np.asarray(log['plans'][1]['predicted'][0]),t,previous)
        np.testing.assert_allclose(previous,delta,atol=1.e-8,rtol=0.)
    d = 1000.*np.linalg.norm(data['state'][:,1:,:2]-z['state'][0,1:,:2],axis=-1)
    gap = z['goal']-data['state'][-1,0,:2]
    u = z['goal']-z['state'][0,0,:2]
    u /= np.linalg.norm(u)
    hits = np.flatnonzero(data['paddle'][forward:].sum(1)>.0001)
    lag = None if not len(hits) else next((int(t-hits[0]-1) for t in times if t>hits[0]),None)
    return dict(samples=len(times),extra=len(ctrl.extra),local_ticks=list(map(int,times)),wait_ticks=lag,
                side_mm=abs(float(1000.*gap@[-u[1],u[0]])),along_mm=float(1000.*gap@u),
                error_mm=float(1000.*np.linalg.norm(gap)),peak_mm=float(d.max()),breach=bool(d.max()>20.))


def audit(root=DEST,publish=False):
    files,rows = {},[]
    for split in old.FAMILIES:
        folder = root/split
        meta = read(folder/'manifest.json')
        ids = schedule(split)
        if (meta['split']!=split or meta['weights']!=digest(clock.ROOT/'clock.npz') or
                digest(folder/'scan.npz')!=meta['scan'] or (folder/'complete.txt').read_text().strip()!='OK' or
                meta['names']!=[f'{m}-{i:03d}' for j,(i,_,_) in enumerate(ids) for m in order(split,j)]):
            raise ValueError('Clock panel incomplete')
        for j,(i,path,log) in enumerate(ids):
            with np.load(path.with_suffix('.npz')) as raw:
                z = dict(raw)
            item = dict(split=split,case=i,first=order(split,j)[0],source=digest(path.with_suffix('.npz')))
            for mode in order(split,j):
                p = folder/f'{mode}-{i:03d}.npz'
                files[p.relative_to(root).as_posix()] = digest(p)
                with np.load(p) as data:
                    item[mode] = check({k:data[k] for k in data.files if not k.endswith(('rgb','depth'))},z,log,mode)
            if any(item['timed'][k]!=item['mid'][k] for k in ('samples','extra')):
                raise ValueError('Budget changed')
            rows.append(item)
    report = dict(files=files,rows=rows,n=len(rows))
    for mode in ('mid','timed'):
        v = [r[mode] for r in rows]
        lag = [r['wait_ticks']*1000./240 for r in v if r['wait_ticks'] is not None]
        report[mode] = dict(samples=sum(r['samples'] for r in v),breaches=sum(r['breach'] for r in v),
                            detected=len(lag),lag_ms=float(np.mean(lag)),
                            **{k:float(np.mean([r[k] for r in v])) for k in ('error_mm','side_mm','peak_mm')})
        print(mode,report[mode])
    rng = np.random.default_rng(170)
    draws = np.concatenate([rng.choice(idx,(5000,len(idx))) for s in old.FAMILIES
                            if (idx:=[j for j,r in enumerate(rows) if r['split']==s])],axis=1)
    report['delta'] = {}
    for k in ('error_mm','side_mm','peak_mm','breach'):
        d = np.array([r['timed'][k]-r['mid'][k] for r in rows])
        report['delta'][k] = np.percentile(d[draws].mean(1),[2.5,97.5]).tolist()
    path = root/'pairs.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,report)
    else:
        compare(report,read(path),'Equal-budget visual timing')
    print(report['delta'])


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    audit(**vars(parser.parse_args()))
