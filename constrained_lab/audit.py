"""Audit both training continuations, complete closed-loop replays and the geometry follow-up."""
from pathlib import Path
import argparse
import numpy as np
from object_lab.observations import digest
from object_lab.protocol import POOL, DEV
from pose_lab.audit import compare, read
from .audit_model import validation
from .model import load
from .score import evaluate, KEYS
from .followup import evaluate as geometry


def checkpoints(root):
    for rel,sha in read(root/'sources.json').items():
        if digest(root.parent/rel)!=sha:
            raise ValueError(f'Changed input {rel}')
    for key,ids,b in [('c19train',POOL,384),('c19val',DEV[:4],48)]:
        with np.load(root/f'training/{key}.npz') as d:
            if d['x'].shape!=(b,241,4,15) or set(d['ids'].ravel())!=set(ids):
                raise ValueError('Wrong shape population or duration')
            if not all(np.isfinite(v).all() for v in d.values()):
                raise ValueError('Nonfinite input')
    parent = root.parent/'objects'
    baseline = load(parent/'model/weights.npz')
    for name in ('model','control'):
        trace = read(root/name/'train.json')
        best = min(trace['history'],key=lambda r:r['score'])
        w = load(root/name/'weights.npz')
        if (best['step']!=trace['selected'] or trace['history'][-1]['step']!=12000
                or trace['steps']!=12000 or trace['physics']!=(name=='model')
                or sum(a.size for k,a in w.items() if k!='gain')!=trace['parameters']):
            raise ValueError('Unexpected selection, optimizer or contact mode')
        for k,v in baseline.items():
            if k.startswith(('arm_id.', 'free_id.', 'sense.')):
                np.testing.assert_array_equal(w[k],v)
        report = validation(root/'training',parent,w,trace['physics'])
        compare(report,read(root/name/'validation.json'),name)
        np.testing.assert_allclose(w['gain'],report['gain'],atol=1.e-5)
        for key in ('xyz_mm','deg','target_mm','score'):
            np.testing.assert_allclose(report[key],best[key],atol=.025)


def audit(root):
    checkpoints(root)
    for key in (*KEYS,'repair'):
        actual = geometry(root) if key=='repair' else evaluate(root,key)
        compare(actual,read(root/f'scores/{key}.json'),key)
        print('Recomputed',key,flush=True)
    print('V19/V20 verified. Two continuation runs, 128 free worlds including the follow-up, '
          '384 paddle pairs, eight RGB-D sequences and 48 closed-loop trials.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root)
