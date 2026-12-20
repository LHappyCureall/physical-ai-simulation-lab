"""Re-run action selection from causal camera and impulse data, including stochastic picks."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from continual_lab.score_replay import _recordings
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from reach_lab.robot import V33_WEIGHTS
from . import planner,robot


def audit(root=robot.ROOT,publish=False,*,robot=robot,planner=planner,label='V59'):
    report = {}
    for block,stage in [('round1','seed'),('round2','round1'),('qualify','round2')]:
        modes,spec,source = robot.protocol(block)
        checkpoint = root/'learning'/stage/'weights.npz'
        models = planner.load_models(checkpoint)
        models[2]['engine'] = Verifier(V33_WEIGHTS,workers=3)
        counts = Counter()
        try:
            for split in spec:
                folder = root/block/split
                meta = read(folder/'manifest.json')
                jobs = list(enumerate(source(split)))
                expected = [f'{m}-{i:03d}' for i,_ in jobs for m in modes]
                if (meta['recordings']!=expected or meta['seed']!=spec[split][0] or
                        meta['model_sha256']!=digest(checkpoint)):
                    raise ValueError('Acquisition sequence or policy hash mismatch')
                check = _recordings((folder,block,split,modes,jobs),planner,models,inspect=False)
                for k in ('trials','decisions','strokes','servo_updates','physics_ticks'):
                    counts[k] += check[k]
                if block=='qualify':
                    continue
                for stem in expected:
                    for p in read(folder/(stem+'.json'))['plans']:
                        if not p['commands'] or 'horizon' not in p:
                            continue
                        h = p['horizon']
                        rows = h['finalists']
                        probs = np.array(h['learning']['behavior_p'])
                        feasible = [i for i,r in enumerate(rows) if r['feasible']]
                        best = min(feasible,key=lambda k:rows[k]['cost_m'])
                        pick = h['selected']
                        if (probs[pick]<=0 or not np.isclose(probs.sum(),1.)
                                or any(probs[j] for j in range(len(rows)) if j not in feasible)):
                            raise ValueError('Invalid exploration distribution')
                        counts['executed_after_probe'] += 1
                        counts['mixed'] += int((probs>0).sum()>1)
                        counts['nongreedy_queue'] += int(pick!=best)
                        counts['nongreedy_action'] += int(rows[pick]['commands'][0]!=rows[best]['commands'][0])
        finally:
            models[2]['engine'].close()
        report[block] = dict(policy=stage,sha256=digest(checkpoint),**counts)
    where = root/'learning/acquisition.json'
    if publish:
        if where.exists():
            raise FileExistsError(where)
        save(where,report)
    else:
        compare(report,read(where),label+' acquisition')
    print(report)
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
