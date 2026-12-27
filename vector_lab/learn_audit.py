"""Checkpoint sensitivity on untouched post-probe states and physically replayed forks."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,learn_data,robot,train

NAMES = ('seed','control','weights')


def checkpoints():
    hashes = read(learn.DEST/'training.json')['hashes']
    models = {}
    for name in NAMES:
        path = learn.DEST/f'{name}.npz'
        if digest(path)!=hashes[name]:
            raise ValueError('Wrong proposal checkpoint')
        models[name] = learn.load(path)
    return models,hashes


def nearest(q,bodies,other,labels):
    """Closest same-body sample in max endpoint displacement and command duration ticks."""
    if not len(other):
        return np.full(len(q),np.inf)
    delta = q[:,None]-other[None]
    spatial = np.linalg.norm(delta[:,:,:4].reshape(len(q),len(other),2,2),axis=3).max(2)*1000.
    cost = np.maximum(spatial,np.abs(delta[:,:,4])*240.)
    return np.where(bodies[:,None]==labels,cost,np.inf).min(1)


def draws(nets,source,z,plan):
    """Compare only the generated set. No inference about execution after swapping weights."""
    _,state,geometry = source
    h = plan['horizon']
    meta = h['vector']
    options = {n:learn.propose(net,state,z['observed'][0],z['goal'],geometry,
                               plan['estimated_friction'],allow_neighbor=meta['allow_neighbor'],limit=16)
               for n,net in nets.items()}
    q,b = options['weights']
    recorded = meta['proposals']
    np.testing.assert_array_equal(b,[r['body'] for r in recorded])
    np.testing.assert_allclose(q,np.array([r['command'] for r in recorded]).reshape(-1,5),
                               atol=1.e-8,rtol=0.)
    i = None
    if meta['selected']:
        f = h['finalists'][h['selected']]
        matches = [j for j,r in enumerate(recorded) if r['kept'] and r['body']==f['body']
                   and r['command']==plan['commands'][0]]
        if len(matches)!=1:
            raise ValueError('Missing selected ray')
        i = matches[0]
    record = dict(generated=len(q),neighbor=int(np.count_nonzero(b)),selected=i)
    for name in NAMES[:2]:
        other,labels = options[name]
        d = nearest(q,b,other,labels)
        record[name] = dict(generated=len(other),neighbor=int(np.count_nonzero(labels)),
                            unmatched=int((d>=1.-1.e-9).sum()),
                            selected_unmatched=bool(i is not None and d[i]>=1.-1.e-9),
                            leading_body_change=bool(len(q) and len(other) and b[0]!=labels[0]))
    return record


def primary(root,models,hashes):
    _,splits,_ = robot.protocol('paired')
    files,rows = {},[]
    contexts,plans = {},{}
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
            path = folder/f'full-{i:03d}'
            log = read(path.with_suffix('.json'))
            files[path.relative_to(root.parent).as_posix()] = [digest(path.with_suffix(ext))
                                                             for ext in ('.npz','.json')]
            if (log['split'],log['case'],log['mode'])!=(split,i,'full'):
                raise ValueError('Mislabeled rollout')
            plan = log['plans'][1]
            if 'vector' not in plan.get('horizon',{}):
                if len(log['actions'])>=2:
                    raise ValueError('Executed an unrecorded second action')
                continue
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
                z = {k:data[k] for k in ('observed','goal')}
            key = (root.name,split,i)
            contexts[key] = learn_data.observation(z,plan,tiles)
            plans[key] = plan
            item = draws(models,contexts[key],z,plan)
            rows.append(dict(split=split,case=i,**item))
    summary = dict(searches=len(rows),generated=sum(r['generated'] for r in rows),
                   neighbor=sum(r['neighbor'] for r in rows),issued=sum(r['selected'] is not None for r in rows))
    for name in NAMES[:2]:
        summary[name] = {k:sum(r[name][k] for r in rows) for k in rows[0][name]}
    return dict(summary=summary,cases=rows),files,contexts,plans


def measured(pairs,plans,models):
    """Score the same two actual returns under each proposal model, without fitting."""
    table = []
    x,y,r = train.batch([t for pair in pairs for t in pair])
    for a,b in pairs:
        if a.layout!=b.layout or not np.array_equal(a.x,b.x):
            raise ValueError('Mismatched post-probe contexts')
        _,s,i = a.layout
        plan = plans[a.layout]
        table.append(dict(split=s,case=i,factual_generated=plan['horizon']['vector']['selected'],
                          reward=[a.reward,b.reward],passes=[a.passed,b.passed]))
    summary = {}
    for name,net in models.items():
        w,m = learn.forward(net,x)[1:]
        ll = learn.density(w,m,y)[0].reshape(-1,2)
        p = np.exp(-np.logaddexp(0.,(ll[:,0]-ll[:,1])/train.TEMPERATURE))
        expected = (1.-p)*r[::2]+p*r[1::2]
        chosen = np.where(p>.5,r[1::2],r[::2])
        metrics = train.paired(net,pairs)
        np.testing.assert_allclose(expected.mean(),metrics['mean_return'],rtol=0.,atol=1.e-10)
        for row,logp,prob,value in zip(table,ll,p,expected,strict=True):
            row[name] = dict(log_density=logp.tolist(),p_alternative=float(prob),mean_return=float(value))
        summary[name] = dict(**metrics,greedy_return=float(chosen.mean()),prefer_alternative=int((p>.5).sum()))
    for name in NAMES[:2]:
        gaps = np.array([r['weights']['mean_return']-r[name]['mean_return'] for r in table])
        summary['minus_'+name] = dict(positive=int((gaps>0.).sum()),negative=int((gaps<0.).sum()),
                                      mean_delta=float(gaps.mean()),max_abs=float(abs(gaps).max()))
    return dict(summary=summary,cases=table)


def contrasts(result,root,plans):
    """Orient each physical comparison by provenance, independent of who won the ranking."""
    schedule = {(s,r['case']):r for s in robot.FAMILIES
                for r in read(root/'forks'/s/'schedule.json')['cases']}
    indices = []
    for row in result['cases']:
        key = row['split'],row['case']
        h = plans[(root.name,*key)]['horizon']
        c = schedule[key]
        flags = [h['finalists'][c[m]]['generated'] for m in ('selected','alternative')]
        if flags[0]!=row['factual_generated'] or (flags[0]!=flags[1])!=c['generation_contrast']:
            raise ValueError('Incorrect proposal provenance')
        row['alternative_generated'] = flags[1]
        if flags[0]!=flags[1]:
            indices.append((row,flags.index(True)))
    if not indices:
        return dict(pairs=0)
    def stats(rows):
        return dict(passes=sum(r['passes'][i] for r,i in rows),
                    mean_return=float(np.mean([r['reward'][i] for r,i in rows])))
    return dict(pairs=len(indices),generated=stats(indices),
                conventional=stats([(r,1-i) for r,i in indices]),
                generated_selected=sum(i==0 for _,i in indices),
                generated_higher=sum(r['reward'][i]>r['reward'][1-i] for r,i in indices),
                generated_only=sum(r['passes'][i] and not r['passes'][1-i] for r,i in indices),
                conventional_only=sum(r['passes'][1-i] and not r['passes'][i] for r,i in indices))


def audit(root=robot.ROOT,*,forks=False,publish=False):
    path = root/('branch_policy.json' if forks else 'policy.json')
    if publish and path.exists():
        raise FileExistsError(path)
    models,hashes = checkpoints()
    result,files,contexts,plans = primary(root,models,hashes)
    if forks:
        pairs = learn_data.branches(files,contexts,root/'forks',root,'v104',3)
        result = measured(pairs,plans,models)
        result['summary']['contrasts'] = contrasts(result,root,plans)
        result.update(temperature=train.TEMPERATURE,source=digest(root/'forks/results.json'))
    result.update(models=hashes,inputs=files)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Proposal checkpoint sensitivity')
    print(result['summary'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=lambda p:Path(p).resolve(),nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--forks',action='store_true')
    audit(**vars(cli.parse_args()))
