"""Post hoc V176 mechanism check. Keep the primary evaluation and policy frozen."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np

from focus_lab.score_trace import load,physical
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from pulse_lab.stop import verify_path
from regain_lab import robot
from regain_lab.impact import prefix
from repeat_lab.score import outcome
from unified_lab.arm_score import _scan

PANELS = ('gate','paired','ablate')
DEST = robot.ROOT/'priority'


def preferred(plan):
    """Choose the best already admitted follow-up. Preserve the approach veto."""
    info = plan.get('regain')
    d = plan.get('descent128')
    if not info or not d or not info['topup'].get('confirmed'):
        return None
    candidates = plan['horizon']['finalists']
    valid = [j for j,r in enumerate(d['rows']) if r and not r['blocked'] and candidates[j]['feasible']
             and candidates[j]['body']==0 and candidates[j]['commands'][0] in info['added']
             and candidates[j]['commands'][0] in info['topup']['commands']]
    return min(valid,key=lambda j:d['rows'][j]['total_m'],default=None)


def sources(split):
    """Enumerate all relevant forks without checking their outcomes."""
    files = read(robot.ROOT/'scores/sources.json')
    for block in PANELS:
        for path in sorted((robot.ROOT/block/split).glob('full-*.json')):
            if digest(path)!=files[path.relative_to(robot.ROOT).as_posix()]:
                raise ValueError('Changed source '+str(path))
            log = read(path)
            for k,p in enumerate(log['plans']):
                pick = preferred(p)
                if pick is not None:
                    yield dict(block=block,case=log['case'],push=k+1,pick=pick,
                               original=p['descent128']['proposed'])


def archived(split,r):
    base = robot.ROOT/r['block']/split
    name = base/f"full-{r['case']:03d}"
    path = name.with_suffix('.npz')
    if digest(path)!=read(robot.ROOT/'scores/sources.json')[path.relative_to(robot.ROOT).as_posix()]:
        raise ValueError('Modified prefix')
    return load(name,(split,r['case'],'full'))


def through(trial,z,k):
    n = int(z['ticks'][k])
    for key in ('tcp','q','state','paddle','contact','phase','command_id','actions','servo_delta','drive'):
        m = (n+1 if key in ('tcp','q','state') else k if key=='actions'
             else int((z['servo_ticks']<n).sum()) if key=='servo_delta' else n)
        np.testing.assert_array_equal(trial[key][:m],z[key][:m],err_msg=key)


def order(ids):
    for j,r in enumerate(ids):
        for repeat in (0,1):
            for arm in ((1,0) if repeat else (0,1)):
                yield 4*j+2*repeat+arm,r,repeat,arm


def run(args):
    from regain_lab import arm,planner
    from regain_lab.freeze import snapshot
    from descent_lab.planner import commit
    compare(snapshot(),read(robot.ROOT/'freeze.json'),'frozen controller')
    if args.count or args.studio or args.renders!=6 or digest(args.model)!=digest(robot.MODEL):
        raise ValueError('Full supplementary schedule only')
    split = args.split
    ids = list(sources(split))
    if not ids:
        raise ValueError('No admitted follow-up')
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = arm.FLOOR+arm.HEIGHT/2+.0001
    scan[:,6] = 1.
    # PhysX uses the original block's nominal mass when the USD bodies are built.
    block, = {r['block'] for r in ids}
    bench = arm.Bench(args.out,6,scan,robot.arm_layout(split,block),
                      robot.protocol(block)[2](split)[0][2],False)
    arm.view.install(bench)
    sha = bench.calibrate(scan)
    planner.warmup(models,bench.inferred,gpu=False)

    class Recorded(arm.Recorded):
        """Feed archived pixels/poses through the last prefix stroke, then resume live."""
        def controlled(self,cmd,*args,policy,**kwargs):
            if self.archive is not None:
                j = len(self.frames['servo_ticks'])
                policy.stream = dict(servo_delta=self.archive['servo_delta'][j:])
            return super().controlled(cmd,*args,policy=policy,**kwargs)

        def splice(self):
            f,z = self.frames,self.archive
            k = len(f['actions'])
            n = int(z['ticks'][k])
            if f['ticks'][-1]!=n:
                raise ValueError('Prefix clock mismatch')
            through(f,z,k)
            for key in ('observed','rgb','depth'):
                f[key][-1] = z[key][k].copy()
            for channel in ('servo','pre','aux'):
                m = int((z[channel+'_ticks']<n).sum())
                if channel!='aux' and len(f[channel+'_ticks'])!=m:
                    raise ValueError('Exposure clock mismatch')
                for key in f:
                    if key.startswith(channel+'_') and key not in ('aux_K','aux_T'):
                        f[key] = list(z[key][:m])
            if k==fork:
                self.archive = None
            return f['observed'][-1]

    names = []
    with patch.object(arm,'Recorded',Recorded):
        for slot,r,repeat,enabled in order(ids):
            z,_ = archived(split,r)
            fork = r['push']-1
            layout = robot.protocol(r['block'])[2](split)[r['case']]
            def timed(*inputs,**options):
                begin = perf_counter()
                p = planner.plan(*inputs,**options)
                if len(inputs[6])==fork:
                    pick = preferred(p)
                    if pick!=r['pick'] or p['descent128']['proposed']!=r['original']:
                        raise ValueError('Changed shortlist')
                    p['priority'] = dict(**r,repeat=repeat,enabled=bool(enabled))
                    if enabled:
                        commit(p,pick,*inputs[:3],models[2],'full')
                p['planning_ms'] = (perf_counter()-begin)*1000.
                return p
            names.append(arm.episode(bench,args.out,split,slot,'full',*layout,models,plan=timed,
                                     probe=prefix(z),archive=z))
    arm._save(args.out/'manifest.json',dict(split=split,ids=ids,scan_sha256=sha,recordings=names,
              isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),hz=240,
              base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
              base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist()))


def audit(root,publish=False,schedule=False):
    rows = []
    for split in robot.FAMILIES:
        ids = list(sources(split))
        if not ids:
            continue
        if schedule:
            print(split)
            continue
        folder = root/split
        meta = read(folder/'manifest.json')
        if (meta['ids']!=ids or (folder/'complete.txt').read_text().strip()!='OK'
                or meta['recordings']!=[f'full-{j:03d}' for j,*_ in order(ids)]):
            raise ValueError('Incomplete recovery panel')
        scan = _scan(folder/'scan.npz',meta['scan_sha256'])
        for j,r,rep,enabled in order(ids):
            z,_ = archived(split,r)
            a,log = load(folder/f'full-{j:03d}',(split,j,'full'))
            physical(a,log,robot.protocol(r['block'])[2](split)[r['case']],meta,scan)
            verify_path(a,log)
            k = r['push']-1
            through(a,z,k)
            for key in ('observed','rgb','depth','ticks'):
                np.testing.assert_array_equal(a[key][:k+1],z[key][:k+1])
            for channel in ('servo','pre','aux'):
                n = int((z[channel+'_ticks']<z['ticks'][k]).sum())
                for name in z:
                    if name.startswith(channel+'_') and name not in ('aux_T','aux_K'):
                        np.testing.assert_array_equal(a[name][:n],z[name][:n])
            p = log['plans'][k]
            if p['priority']!=dict(**r,repeat=rep,enabled=bool(enabled)) or preferred(p)!=r['pick']:
                raise ValueError('Unexpected priority policy')
            cmd = p['horizon']['finalists'][r['pick']]['commands'][0]
            used = bool(len(a['actions'])>k and np.array_equal(a['actions'][k],cmd))
            result = outcome(a['state'],a['goal'])
            end = a['ticks'][min(k+1,len(a['ticks'])-1)]
            rows.append(dict(split=split,slot=j,**p['priority'],executed=used,
                             after_mm=float(1000.*np.linalg.norm(a['state'][end,0,:2]-a['goal'])),**result))
    if schedule:
        return
    path = root/'audit.json'
    result = dict(rows=rows,files={p.relative_to(root).as_posix():digest(p) for p in sorted(root.glob('*/*'))
                                   if p.suffix in ('.json','.npz')})
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'supplementary recovery')
    for q in rows:
        print(q['split'],q['slot'],q['executed'],round(q['after_mm'],2),round(q['final_mm'],2),
              round(q['peak_mm'],2),q['success'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=DEST)
    cli.add_argument('--schedule',action='store_true')
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
