"""V88. Re-score the issued V88 candidate sets with V83 and both V88 policy variants."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fork_lab import policy_audit as common
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,robot
from .score_protocol import verify_schedule


def project(plan,goal):
    """Use the independent early-controller cost reconstruction with all fixed terms included."""
    h = plan.get('horizon')
    if h is None:
        return plan
    fixed = ('world_cost_m','stage_cost_m','drive_cost_m','guard_cost_m','fork_cost_m',
             'safety_cost_m','recovery_cost_m')
    pool = []
    for f in h['finalists']:
        total = sum(f[k] for k in fixed)
        if not np.isfinite(total):
            raise ValueError('Unusable fixed cost')
        pool.append(dict(f,fork_cost_m=total))
    return dict(plan,horizon=dict(h,finalists=pool))


def rename(data):
    """Use checkpoint names instead of the historical acquisition stages in the shared auditor."""
    if isinstance(data,list):
        return [rename(v) for v in data]
    if not isinstance(data,dict):
        return data
    def key(k):
        return k.replace('seed','v83').replace('round1','control').replace('round2','v88')
    return {key(k):rename(v) for k,v in data.items()}


def audit(root,publish=False):
    target = root/'policy.json'
    if publish and target.exists():
        raise FileExistsError(target)
    log = read(robot.MODEL.parent/'training.json')
    paths = dict(seed=robot.SEED,round1=robot.MODEL.parent/'control.npz',round2=robot.MODEL)
    hashes = {k:digest(v) for k,v in paths.items()}
    expected = dict(seed=log['details']['teacher'],round1=log['hashes']['control'],
                    round2=log['hashes']['weights'])
    if hashes!=expected:
        raise ValueError('Changed policy or teacher')
    models = {k:learn.load(v) for k,v in paths.items()}
    families,modes,generate = verify_schedule(robot,'paired')
    specs = robot.protocol('paired')[1]
    rows,files = [],{}
    for split in families:
        folder = root/'paired'/split
        manifest = read(folder/'manifest.json')
        layouts = generate(split)
        roster = [f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or manifest['seed']!=specs[split][0] or manifest['recordings']!=roster
                or manifest['model_sha256']!=hashes['round2'] or manifest['seed_sha256']!=hashes['seed']
                or (manifest['block'],manifest['split'])!=('paired',split)):
            raise ValueError('Incomplete or inconsistent paired deployment')
        for i,layout in enumerate(layouts):
            stem = folder/f'full-{i:03d}'
            files[f'{split}-{i:03d}'] = [digest(stem.with_suffix(s)) for s in ('.npz','.json')]
            rows.extend(common.trial(stem,split,i,models,layout,project=project))
    report = dict(weights=rename(hashes),inputs=files,**rename(common.summarize(rows,len(files))),
                  v88_minus_v83=common.paired_errors(rows,list(files),seed=88083))
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'V88 policy audit')
    print('executed',len(rows),'prediction',report['prediction'])
    for k,s in report['comparisons'].items():
        print(k,'commands',s['command_changes'],'bodies',s['body_changes'],'layouts',s['layouts_changed'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
