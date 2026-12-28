"""Replay V112 pre-shortlist evidence and compare proposal checkpoints at fixed observations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from vector_lab.learn_audit import draws
from .learn_support import stats
from . import learn,learn_data,robot

NAMES = ('seed','control','clone','weights')


def checkpoints():
    report = read(learn.DEST/'training.json')
    models = {}
    if report['v108']!=digest(robot.BASEGEN):
        raise ValueError('Wrong V108 seed')
    for name in NAMES:
        path = learn.DEST/f'{name}.npz'
        if digest(path)!=report['hashes'][name]:
            raise ValueError('Mismatched checkpoint')
        models[name] = learn.load(path)
    for key in learn.EXTRA:
        for name in NAMES[:-1]:
            np.testing.assert_array_equal(models[name][key],models['weights'][key])
    prior = learn.previous.load()
    for k in learn.SHAPES:
        for name in ('seed','control'):
            np.testing.assert_array_equal(prior[k],models[name][k])
    return models,report['hashes']


def feasible_first(h):
    raw = h['rescue']['primary'] if 'rescue' in h else h
    if 'rescue' in h and any(r['feasible'] for r in raw['finalists']):
        raise ValueError('Recovery hid a feasible first search')
    return any(r['generated'] and r['feasible'] for r in raw['finalists'])


def trial(models,key,tiles,log,z):
    if len(log['plans'])<2 or 'vector' not in log['plans'][1].get('horizon',{}):
        if len(z['actions'])>=2:
            raise ValueError('Missing proposal evidence')
        return
    plan = log['plans'][1]
    h = plan['horizon']
    v = h['vector']
    source = learn_data.observation(z,plan,tiles)
    actor = models['weights']
    p = learn.support(actor,source[1],z['observed'][0],z['goal'],source[2],plan['estimated_friction'],
                      scores_mm=v['scores_mm'],generated=v['generated'])
    cut = learn.threshold(actor)
    np.testing.assert_allclose([p,cut],[v['support'],v['cutoff']],atol=1.e-9,rtol=0.)
    fallback = bool(v['fallback'])
    if fallback!=(p<cut and v['candidates']>v['generated']):
        raise ValueError('Mismatch in fallback decision')
    # Seed and online control share identical prior actor parameters.
    row = draws(dict(seed=models['seed'],control=models['clone'],weights=actor),source,z,plan)
    row['clone'],row['control'] = row['control'],row['seed']
    feasible = feasible_first(h)
    row.update(split=key[1],case=key[2],support=p,low=p<cut,fallback=fallback,
               feasible=feasible,rescue='rescue' in h,executed=len(z['actions'])>=2)
    if row['executed']:
        example = learn_data.sample(key,'v112',source,log,z)
        q,m,u = learn.value(actor,example.x[None],example.action[None])
        row.update(prediction=float(q[0]),mean=float(m[0]),leverage=float(u[0]),reward=example.reward)
    return row


def summarize(rows,threshold,prior):
    summary = dict(searches=len(rows),generated=sum(r['generated'] for r in rows),
                   neighbor=sum(r['neighbor'] for r in rows),issued=sum(r['selected'] is not None for r in rows))
    for name in NAMES[:-1]:
        summary[name] = {k:sum(r[name][k] for r in rows) for k in rows[0][name]}
    truth = np.array([r['feasible'] for r in rows],dtype=float)
    p = np.array([r['support'] for r in rows])
    summary['support'] = dict(**stats(truth,p,threshold,prior),threshold=threshold,
            accepted=len(rows),fallback=sum(r['fallback'] for r in rows),
            feasible_when_accepted=int(truth.sum()),
            feasible_expanded=sum(r['feasible'] and r['fallback'] for r in rows),
            retries=sum(r['rescue'] for r in rows))
    issued = [r for r in rows if r['executed']]
    observed = np.array([r['reward'] for r in issued])
    pred = np.array([r['prediction'] for r in issued])
    summary['critic'] = dict(n=len(issued),observed=float(observed.mean()),predicted=float(pred.mean()),
        rmse=float(np.mean((pred-observed)**2)**.5),mae=float(np.mean(abs(pred-observed))))
    return summary


def audit(root=robot.ROOT,publish=False):
    target = root/'policy.json'
    if publish and target.exists():
        raise FileExistsError(target)
    models,hashes = checkpoints()
    _,splits,_ = robot.protocol('paired')
    files,rows = {},[]
    for split in robot.FAMILIES:
        folder = root/'paired'/split
        manifest = read(folder/'manifest.json')
        recordings = [f'{m}-{i:03d}' for i in range(27) for m in ('v46','full')]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or manifest['recordings']!=recordings or manifest['seed']!=splits[split][0]
                or manifest['model_sha256']!=hashes['weights'] or manifest['block']!='paired'
                or manifest['control_sha256']!=hashes['control']):
            raise ValueError('Incomplete panel or wrong policy')
        scan = folder/'scan.npz'
        if digest(scan)!=manifest['scan_sha256']:
            raise ValueError('Changed observation geometry')
        for file in (scan,folder/'manifest.json'):
            files[file.relative_to(root.parent).as_posix()] = digest(file)
        with np.load(scan,allow_pickle=False) as data:
            tiles = tuple(data[f'cells_{i}'] for i in range(3))
        for i in range(27):
            stem = folder/f'full-{i:03d}'
            log,z = learn_data.load(stem,files,root)
            if (log['split'],log['case'],log['mode'])!=(split,i,'full'):
                raise ValueError('Mislabeled rollout')
            item = trial(models,(root.name,split,i),tiles,log,z)
            if item:
                rows.append(item)
    summary = summarize(rows,learn.threshold(models['weights']),
                        read(learn.DEST/'training.json')['support']['base_rate'])
    report = dict(summary=summary,cases=rows,models=hashes,inputs=files)
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Checkpoint audit')
    print(report['summary'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
