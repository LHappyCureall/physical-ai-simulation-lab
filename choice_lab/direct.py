"""Exploratory deployment of the binary V158 actor on V160 third-push histories."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import os
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from phase_lab.safe import features
from pose_lab.audit import compare,read
from . import robot, returns, impact


def policy(plan,observed,goal,h):
    """Run on the two most separated same-body options relative to the no-update winner."""
    if len(h)!=2:
        raise ValueError('Need exactly two completed pushes')
    ranking = impact.choices(plan)
    if not ranking:
        return None
    i = ranking['norl']
    pool = plan['horizon']['finalists']
    if pool[i]['body']!=0:
        return None
    def cmd(j):
        return np.asarray(pool[j]['commands'][0][:4])
    distance,j = max(((np.linalg.norm(cmd(j)-cmd(i)),j)
                      for j,r in enumerate(plan['descent128']['rows'])
                      if r and not r['blocked'] and pool[j]['feasible'] and pool[j]['body']==0),
                     default=(0.,None))
    if distance<.002:
        return None
    x = features(observed,h[0][0],goal,3,plan['estimated_friction'],plan['estimated_mass'],
                 h,[pool[i],pool[j]])
    detail = returns.estimates(returns.load(),x,'full')[1]
    return dict(base=i,alternative=j,choose=j if detail['excess']>0. else i,
                separation_mm=float(distance*1000.),**detail)


def prior(root,split,case):
    path = root/'paired'/split/f'full-{case:03d}'
    log = read(path.with_suffix('.json'))
    if len(log['plans'])<3:
        return None
    # Only commands and sensor states through the second push. Ignore outcomes,
    # later observations and the approach check at the third push.
    with np.load(path.with_suffix('.npz')) as f:
        x,goal,a = f['observed'][:3],f['goal'],f['actions'][:2]
    h = [(x[k],a[k],x[k+1],log['hand_impulse_Ns'][k]) for k in range(2)]
    return policy(log['plans'][2],x[2],goal,h)


def schedule(root,split):
    return [(i,d) for i in range(27) if (d:=prior(root,split,i)) is not None]


def changes(root,split):
    return [(i,d) for i,d in schedule(root,split) if d['choose']!=d['base']]


def inputs():
    return {k:digest(robot.ROOT.parents[1]/k) for k in ('choice_direct.py','choice_lab/direct.py',
            'reference/choice/freeze.json','reference/choice/returns/weights.npz')}


def validate():
    compare(inputs(),read(robot.ROOT/'supplement.json'),'exploratory protocol')


def run(args):
    from . import arm,planner
    from .freeze import snapshot
    from descent_lab.planner import commit
    validate()
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'controller')
    if args.count or args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Use the fixed model and all decisions')
    root = args.out.parent.parent
    split = args.split
    rows = changes(root,split)
    layouts = robot.protocol('paired')[2](split)
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    b = arm.Bench(args.out,6,scan,robot.arm_layout(split),layouts[0][2],False)
    arm.view.install(b)
    sha = b.calibrate(scan)
    planner.warmup(models,b.inferred,gpu=False)
    names = []
    for index,(i,d) in enumerate(rows):
        z,_ = impact.load(root/'paired'/split/f'full-{i:03d}',(split,i,'full'))
        probe = impact.prefix(z)
        for m in robot.order(('full','norl'),split,index):
            def select(*args,**options):
                begin = perf_counter()
                x,goal,n,models,inferred,mode,h = args
                result = planner.plan(x,goal,n,models,inferred,'norl',h,**options)
                if n==3:
                    live = policy(result,x,goal,h)
                    if not live or (live['base'],live['choose'])!=(d['base'],d['choose']):
                        raise ValueError('Online choice diverged')
                    result['direct'] = live
                    if mode=='full':
                        result['descent128']['proposed'] = live['choose']
                        commit(result,live['choose'],x,goal,n,models[2],'full')
                result['planning_ms'] = (perf_counter()-begin)*1000
                return result
            names.append(arm.episode(b,args.out,split,i,m,*layouts[i],models,plan=select,
                                     probe=probe,archive=z))
    arm._save(args.out/'manifest.json',dict(split=split,ids=[i for i,d in rows],
              scan_sha256=sha,recordings=names,protocol=inputs(),hz=240,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
              base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
              base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist()))


def check(root,publish=False):
    validate()
    summary,details = {},[]
    for s in robot.FAMILIES:
        all_rows = schedule(root,s)
        changed = [(i,d) for i,d in all_rows if d['base']!=d['choose']]
        summary[s] = dict(eligible=len(all_rows),changed=len(changed))
        if not changed:
            continue
        folder = root/'direct'/s
        meta = read(folder/'manifest.json')
        expected = [f'{m}-{i:03d}' for j,(i,d) in enumerate(changed)
                    for m in robot.order(('full','norl'),s,j)]
        if (meta['recordings']!=expected or meta['ids']!=[i for i,d in changed] or meta['protocol']!=inputs()
                or (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
            raise ValueError('Incomplete direct test')
        scan = impact._scan(folder/'scan.npz',meta['scan_sha256'])
        for i,d in changed:
            original,old = impact.load(root/'paired'/s/f'full-{i:03d}',(s,i,'full'))
            prefix = impact.history(original,old,2)
            record = dict(split=s,case=i,prefix=prefix,decision=d)
            for m in ('full','norl'):
                z,log = impact.load(folder/f'{m}-{i:03d}',(s,i,m))
                impact.physical(z,log,robot.protocol('paired')[2](s)[i],meta,scan)
                if impact.history(z,log,2)!=prefix:
                    raise ValueError('Physical prefix changed')
                plan = log['plans'][2]
                j = d['choose' if m=='full' else 'base']
                if plan['descent128']['proposed']!=j or plan['direct']['choose']!=d['choose']:
                    raise ValueError('Unexpected command')
                kept = len(z['actions'])>2 and plan['descent128']['selected']==j
                if kept:
                    np.testing.assert_allclose(z['actions'][2],old['plans'][2]['horizon']['finalists'][j]['commands'][0],
                                               atol=1.e-7,rtol=0.)
                record[m] = dict(**impact.outcome(z['state'],z['goal']),kept=kept)
            details.append(record)
    report = dict(summary=summary,rows=details,protocol=inputs(),
                  files={p.relative_to(root).as_posix():digest(p) for p in sorted((root/'direct').glob('*/*'))
                         if p.suffix in ('.json','.npz')})
    path = root/'scores/direct.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,report)
    else:
        compare(report,read(path),'direct matched replays')
    print(summary)
    for m in ('norl','full'):
        print(m,*(sum(r[m][k] for r in details) for k in ('kept','success','breach')))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    flags = cli.add_mutually_exclusive_group()
    for name in ('publish','freeze','schedule'):
        flags.add_argument('--'+name,action='store_true')
    args = cli.parse_args()
    if args.freeze:
        output = robot.ROOT/'supplement.json'
        if output.exists() or (args.root/'direct').exists() or (args.root/'scores').exists():
            raise FileExistsError('Exploratory protocol must precede the replay and scoring')
        save(output,inputs())
    elif args.schedule:
        validate()
        for split in robot.FAMILIES:
            if changes(args.root,split):
                print(split)
    else:
        check(args.root,args.publish)
