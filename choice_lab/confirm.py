"""Post-hoc repeatability check, excluded from estimates of overall performance."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import direct,impact,robot

REPEATS = 3


def cases(root):
    return [r for r in read(root/'scores/direct.json')['rows']
            if r['full']['success']!=r['norl']['success']]


def schedule(root,split):
    """Balance execution order over four runs including the initial realization."""
    first = read(root/'direct'/split/'manifest.json')['recordings']
    for row in cases(root):
        if row['split']!=split:
            continue
        i = row['case']
        names = [m.split('-')[0] for m in first if m.endswith(f'-{i:03d}')]
        if set(names)!={'full','norl'} or len(names)!=2:
            raise ValueError('Missing treatment or control')
        for k in range(REPEATS):
            yield i,names[::-1] if k%2==0 else names


def run(args):
    from . import arm,planner
    from .freeze import snapshot
    from descent_lab.planner import commit
    direct.validate()
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'controller')
    if args.count or args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Fixed full repeat protocol required')
    root,split = args.out.parent.parent,args.split
    layouts = robot.protocol('paired')[2](split)
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    bench = arm.Bench(args.out,6,scan,robot.arm_layout(split),layouts[0][2],False)
    arm.view.install(bench)
    sha = bench.calibrate(scan)
    planner.warmup(models,bench.inferred,gpu=False)
    names = []

    def plan(x,goal,n,models,inferred,mode,h,**options):
        begin = perf_counter()
        p = planner.plan(x,goal,n,models,inferred,'norl',h,**options)
        if n==3:
            d = direct.policy(p,x,goal,h)
            if d is None or d['choose']==d['base']:
                raise ValueError('No treatment difference')
            p['direct'] = d
            if mode=='full':
                p['descent128']['proposed'] = d['choose']
                commit(p,d['choose'],x,goal,n,models[2],'full')
        p['planning_ms'] = 1000*(perf_counter()-begin)
        return p

    for j,(i,modes) in enumerate(schedule(root,split)):
        z,_ = impact.load(root/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        probe = impact.prefix(z)
        for mode in modes:
            names.append(arm.episode(bench,args.out,split,j,mode,*layouts[i],models,
                                     plan=plan,probe=probe,archive=z))
    arm._save(args.out/'manifest.json',dict(split=split,recordings=names,scan_sha256=sha,
              source=digest(root/'scores/direct.json'),hz=240,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
              base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
              base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist()))


def audit(root,publish=False):
    direct.validate()
    rows = []
    for split in sorted({r['split'] for r in cases(root)}):
        folder = root/'confirm'/split
        meta = read(folder/'manifest.json')
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['source']!=digest(root/'scores/direct.json') or meta['split']!=split):
            raise ValueError('Inconsistent repeat manifest')
        scan = impact._scan(folder/'scan.npz',meta['scan_sha256'])
        names = []
        for j,(i,modes) in enumerate(schedule(root,split)):
            source = next(r for r in cases(root) if (r['split'],r['case'])==(split,i))
            row = dict(split=split,case=i,repeat=1+j%REPEATS)
            for m in modes:
                stem = f'{m}-{j:03d}'
                names.append(stem)
                z,l = impact.load(folder/stem,(split,j,m))
                impact.physical(z,l,robot.protocol('paired')[2](split)[i],meta,scan)
                if impact.history(z,l,2)!=source['prefix']:
                    raise ValueError('Pre-contact state changed')
                p = l['plans'][2]
                idx = source['decision']['base' if m=='norl' else 'choose']
                if p['descent128']['proposed']!=idx:
                    raise ValueError('Changed initial proposal')
                kept = p['descent128']['selected']==idx and len(z['actions'])>2
                if kept:
                    with np.load(root/'direct'/split/f'{m}-{i:03d}.npz') as a:
                        np.testing.assert_allclose(z['actions'][2],a['actions'][2],rtol=0.,atol=1.e-7)
                row[m] = dict(**impact.outcome(z['state'],z['goal']),kept=kept)
            rows.append(row)
        compare(names,meta['recordings'],'balanced replay order')
    result = dict(source=digest(root/'scores/direct.json'),rows=rows,
                  files={p.relative_to(root).as_posix():digest(p) for p in sorted((root/'confirm').glob('*/*'))
                         if p.suffix in ('.npz','.json')})
    dest = root/'scores/confirm.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'repeatability')
    print([(r['split'],r['case'],r['norl']['success'],r['full']['success']) for r in rows])


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--publish',action='store_true')
    audit(**vars(parser.parse_args()))
