"""V129. Repeat historical probes and acquire independent complementary images."""
from argparse import ArgumentParser
import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from unified_lab.vision import estimate
from . import view,robot

ROOT = robot.ROOT/'probe'
SUBSET = (0,1,2,3,4,5)


def run(args):
    from descent_lab.planner import load_models,plan,warmup
    from object_lab.arm import PropertyBench
    from pose_lab.arm import Trace,PARK
    from probe_push.franka_scene import K,T
    from pose_lab.geometry import FLOOR,HEIGHT
    if digest(args.model)!=digest(robot.MODEL) or args.studio or args.renders!=6:
        raise ValueError('Unexpected sensor or pretrained model')
    old = robot.v128
    s = args.split
    rows = old.protocol('paired')[2](s)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = PropertyBench(args.out,6,scan,old.arm_layout(s),rows[0][2],False)
    view.install(bench)
    calibration = bench.calibrate(scan)
    models = load_models(args.model)
    warmup(models,bench.inferred,gpu=False)
    records = []
    for i in SUBSET[:args.count]:
        initial,goal,props = rows[i]
        previous = read(old.ROOT/'paired'/s/f'full-{i:03d}.json')
        for j in range(2):
            prop = bench.configure(initial,goal,props)
            trace = Trace(bench,False)
            obs = trace.measure()
            p = plan(obs,goal,5,models,bench.inferred,'full',[])
            trace.stroke(p['commands'][0])
            trace.measure()
            burst = [bench.pixels() for _ in range(2)]
            # Remain above the intended second contact. No second stroke is issued.
            xy = (previous['plans'][1]['commands'][0][:2] if previous['plans'][1]['commands']
                  else trace.frames['observed'][1][0,:2])
            trace.glide(np.r_[xy,PARK[2]],.55,'approach')
            start = bench.tcp()
            target = np.r_[xy, FLOOR+HEIGHT/2]
            for step in range(1,45):
                t = step/72.
                trace.step(start+(target-start)*t*t*(3-2*t),'descend')
            rgb,depth = bench.pixels()
            side_rgb,side_depth = view.side(bench)
            f = trace.frames
            stem = f'case-{i:03d}-{j}'
            path = args.out/(stem+'.npz')
            np.savez_compressed(path,**{k:np.asarray(v) for k,v in f.items()},goal=goal,K=K,T=T,
                burst_rgb=np.stack([a for a,b in burst]),burst_depth=np.stack([b for a,b in burst]),
                pre_rgb=rgb,pre_depth=depth,aux_rgb=side_rgb,aux_depth=side_depth,
                aux_K=view.K2,aux_T=view.T2)
            records.append(dict(stem=stem,case=i,repeat=j,sha256=digest(path),
                                properties=prop,approach_xy=list(map(float,xy))))
            print('[Focus] probe',s,i,j,flush=True)
    save(args.out/'manifest.json',dict(split=s,records=records,scan_sha256=calibration))


def measure(folder):
    from unified_lab.arm_score import _scan
    meta = read(folder/'manifest.json')
    scan = _scan(folder/'scan.npz',meta['scan_sha256'])
    if (meta['split']!=folder.name or (folder/'complete.txt').read_text().strip()!='OK'
            or [(r['case'],r['repeat']) for r in meta['records']]!=[(i,j) for i in SUBSET for j in range(2)]):
        raise ValueError('Incomplete probe panel')
    rows = []
    for r in meta['records']:
        path = folder/(r['stem']+'.npz')
        if digest(path)!=r['sha256']:
            raise ValueError('Changed probe')
        with np.load(path) as f:
            z = dict(f)
        end = int(z['ticks'][1])
        truth = z['state'][end,:,:2].astype(float)
        raw = estimate(z['rgb'][1],z['depth'][1],*scan,tabletop=True)
        np.testing.assert_allclose(raw,z['observed'][1],rtol=0.,atol=1.e-6)
        burst = [estimate(a,b,*scan,tabletop=True) for a,b in zip(z['burst_rgb'],z['burst_depth'],strict=True)]
        corrected = view.consensus([raw,*burst])
        main = estimate(z['pre_rgb'],z['pre_depth'],*scan,tabletop=True)
        aux = estimate(z['aux_rgb'],z['aux_depth'],view.K2,view.T2,scan[2],tabletop=True)
        fused = view.fuse(main,aux,corrected,'pre')
        added = view.valid(fused) & ~view.valid(main)
        error = 1000.*np.linalg.norm(fused[added,:2]-z['state'][-1,added,:2],axis=1)
        if len(z['phase'])!=end+200 or end<500 or len(z['actions'])!=1:
            raise ValueError('Invalid clock')
        rows.append(dict(split=folder.name,case=r['case'],repeat=r['repeat'],
                         top=int(view.valid(main).sum()),fused=int(view.valid(fused).sum()),
                         added_mm=error.tolist(),body_xy=truth.tolist(),command=z['actions'][0].tolist(),
                         raw_mm=(1000.*np.linalg.norm(raw[:,:2]-truth,axis=1)).tolist(),
                         updated_mm=(1000.*np.linalg.norm(corrected[:,:2]-truth,axis=1)).tolist()))
    return rows


def audit(publish=False):
    rows = sum([measure(ROOT/s) for s in robot.FAMILIES],[])
    def report(x):
        a = np.asarray(x)
        if not a.size or not np.isfinite(a).all():
            raise ValueError('No valid measurements')
        return dict(n=int(a.size),mean=float(a.mean()),p95=float(np.percentile(a,95)),maximum=float(a.max()))
    distances = [1000.*np.linalg.norm(np.subtract(a['body_xy'],b['body_xy']),axis=1).max()
                 for a,b in zip(rows[::2],rows[1::2])]
    result = dict(rows=rows,gap=report(distances),primary=sum(r['top'] for r in rows),
                  fused=sum(r['fused'] for r in rows),restored=report([v for r in rows for v in r['added_mm']]),
                  raw=report([r['raw_mm'] for r in rows]),consensus=report([r['updated_mm'] for r in rows]))
    path = ROOT/'audit.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'Probe sensitivity')
    print({k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
