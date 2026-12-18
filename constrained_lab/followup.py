"""Exploratory geometry repair, plus a separate six-body check on unseen seeds."""
from pathlib import Path
import argparse
import numpy as np
from object_lab.check import validate
from object_lab.model import pack, identify, CENTER, WIDTH
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.score import metrics, window
from unified_lab.shapes import catalog, offsets
from .model import load, forecast
from .overlap import measure
from .separate import repair


def evaluate(root):
    result = {}
    w = load(root/'model/weights.npz')
    for key in ('c19five','c19eight','c19check'):
        src = root/('check' if key=='c19check' else 'data')
        meta = validate(src,key)
        d = pack(src,key)
        layout = [offsets(catalog()[i]) for i in d['ids'][0]]
        z = identify(d['p'],w,len(layout))
        mass = CENTER[0]+WIDTH[0]*z[...,0].clip(-1,1)
        with np.load(src/f'{key}.npz') as a:
            before,_ = forecast(a['state0'],a['force'],layout,w,z)
            after = repair(before,layout,mass)
            truth,pair = a['state'][:,12::12,:,:7],a['pair']
        np.testing.assert_array_equal(before[...,2:],after[...,2:])
        first,second = window(pair),window(pair,True)
        row = dict(capture=meta,reference=measure(truth,layout,stride=1))
        for name,p in [('before',before),('after',after)]:
            v = metrics(p,truth,first,second,layout)
            v['pair_overlap'] = measure(p,layout,stride=1)
            row[name] = v
        row['gain_mm'] = paired(row['before']['xyz_mm']['per_world'],row['after']['xyz_mm']['per_world'])
        row['shift_mm'] = float(np.linalg.norm(before[...,:3]-after[...,:3],axis=-1).mean()*1000)
        result[key] = row
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root
    save(root/'scores/repair.json',evaluate(root))
