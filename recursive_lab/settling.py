"""Post-hoc low-speed stabilization, tested on a separate six-body split."""
from pathlib import Path
import argparse
import numpy as np
import torch
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.score import window
from spatial_lab.score import impacts, summarize
from spatial_lab import model as prior
from .model import forecast
from .score import _sources


def evaluate(root):
    torch.set_num_threads(1)
    key = 'r24check'
    parent,meta,s,f,cmd,x,contacts,layout,z = _sources(root,key)
    w = prior.load(root/'model/weights.npz')
    events = impacts(contacts)
    first,second = window(contacts),window(contacts,True)
    methods = {}
    for mode in ('v21','residual','settle'):
        if mode=='v21':
            pred = prior.forecast(s,f,layout,parent,z)[0]
        else:
            pred,twist,counts = forecast(s,f,layout,w,z,mode,stats=True)
        row = summarize(pred,x[...,:7],layout,first,second,events,False)
        if mode!='v21':
            row['contact_counts'] = counts
            speed = np.linalg.norm(twist[...,:3],axis=-1)
            angular = np.linalg.norm(twist[...,3:],axis=-1)
            # True low motion is an evaluation stratum. The model only
            # sees its own state and the prescribed forces.
            quiet = ((np.linalg.norm(x[...,7:10],axis=-1)<.005) &
                     (np.linalg.norm(x[...,10:],axis=-1)<.1))
            row['reference_rest'] = dict(body_samples=int(quiet.sum()),
                predicted_spin_rad_s=float(angular[quiet].mean()),
                predicted_speed_m_s=float(speed[quiet].mean()))
        methods[mode] = row
        print(mode,row['angle_deg']['mean'],flush=True)
    diff = {key:paired(methods['residual'][key]['per_world'],methods['settle'][key]['per_world'])
            for key in ('angle_deg','xyz_mm')}
    return dict(capture=meta,methods=methods,gain=diff)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    save(args.root/'scores/settling.json',evaluate(args.root))
