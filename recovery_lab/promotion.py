"""V88 automatic qualification and promotion. The test cohort is never used for fitting."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot,criteria


def assets():
    return {k:digest(getattr(robot,k)) for k in ('MODEL','SEED','WORLD','DRIVE','SAFETY',
                                                  'TERMINAL','LIBRARY','POLICY','HARD','ONSET')}


def schedule(bench,block):
    if block!='gate' or bench.QUALIFY!=dict(gate=(88051,3,('v46','full'))):
        raise ValueError('Wrong development schedule')
    modes,splits,source = bench.protocol(block)
    return tuple(splits),modes,source


def qualified(root):
    from .score import evaluate, study
    counts = robot.independence()
    if counts['v88_gate']!=12 or counts['v88']!=120:
        raise ValueError('Wrong cohort size')
    records, hashes = [],{}
    for split in robot.FAMILIES:
        folder = root/'gate'/split
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete qualification')
        group = evaluate(folder,'gate',split,schedule=schedule)
        records.extend(group['cases'])
        for file in sorted(folder.iterdir()):
            if file.suffix in ('.npz','.json','.txt'):
                hashes[split+'/'+file.name] = digest(file)
    stats = study(records,('v46','full'))
    result = compact(stats,len(records))
    return dict(**result, checks=criteria.gate(result['v46'],result['full']),
                hashes=hashes, models=assets(), counts=counts,
                decisions=[dict(split=r['split'],case=r['case'],
                                **{m:{k:r[m][k] for k in ('success','final_mm','peak_mm')}
                                   for m in ('v46','full')}) for r in records])


def compact(stats,n):
    return {m:dict(layouts=n,successes=stats[m]['successes'],breaches=stats[m]['breaches'],
                   p95_ms=stats[m]['all_calls']['p95_ms']) for m in ('v46','full')}


def checkpoint(root):
    training = read(robot.MODEL.parent/'training.json')
    if training['hashes']['weights']!=digest(robot.MODEL) or len(training['rounds'])!=2:
        raise ValueError('Wrong retention record')
    return not bool(training['rounds'][-1]['rollback'])


def decide(root):
    from .score_report import report
    from .score_protocol import stability
    report(root)
    gate = qualified(root)
    compare(gate,read(root/'gate/results.json'),'Qualification')
    stats = read(root/'scores/paired.json')
    s = compact(stats,stats['layouts'])
    angular = read(root/'rollout.json')['paired']['full']
    info = stability(angular)
    upper = (info['pooled_ci95'] or [0.,180.])[1]
    n = angular['all']['4']['windows']
    result = criteria.select(gate['checks'],s['v46'],s['full'],upper,n,checkpoint(root))
    hashes = {name:digest(root/name) for name in ('scores/summary.json','scores/paired.json',
              'scores/ablate.json','scores/replay.json','rollout.json','gate/results.json')}
    return dict(**result,qualification=gate['checks'],testing=s,rotation=info,models=assets(),hashes=hashes)


def active(root=robot.ROOT):
    """Use the conservative baseline unless a complete matching receipt exists."""
    try:
        recorded = read(root/'promotion.json')
        decision = decide(root)
        compare(decision,recorded,'Deployment decision')
        return decision['default']
    except (OSError,KeyError,ValueError,TypeError,AssertionError,IndexError):
        return 'v46'


def run(root,gate=False,publish=False):
    dest = root/('gate/results.json' if gate else 'promotion.json')
    if publish and dest.exists():
        raise FileExistsError(dest)
    result = qualified(root) if gate else decide(root)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'Automatic policy selection')
    print({k:v for k,v in result.items() if k not in ('hashes','counts','decisions','models')})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--gate',action='store_true')
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
