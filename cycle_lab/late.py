"""Post hoc fifth-push budget study. These alternative actions were never executed."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
from budget_lab.branch import history
from clearance_lab.opportunity import available
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import check
from unified_lab.arm_score import _scan
from . import planner,robot,search
from .score_protocol import roster


class MoreReviews(search.Strategy):
    def reviews(self,cap,depth):
        if self.left!=1:
            raise ValueError('Only the last push may be replanned here')
        return 24


class Untrimmed(MoreReviews):
    def initial(self,geometry,cache,cap):
        u,b = search.Adaptive.initial(self,geometry,cache,cap)
        extra = search.library.propose(cache['strokes'],self.s,self.o,self.g,self.mu,geometry,True)
        self.stats = dict(gpu=False,generated=len(extra),screened=len(u)+len(extra),
                          kept=len(u)+len(extra),fork=False,tested_children=0,rotation=True)
        return np.vstack((u,extra)),np.r_[b,np.zeros(len(extra),int)]


def audit(root,publish):
    out = root/'late.json'
    if publish and out.exists():
        raise FileExistsError(out)
    models = planner.load_models()
    cache = models[2]
    cache['engine'] = Verifier(V33_WEIGHTS,workers=3)
    rows = []
    try:
        for s in robot.FAMILIES:
            folder = root/'paired'/s
            layout = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
            for family,i in roster('paired'):
                if family!=s:
                    continue
                stem = folder/f'full-{i:03d}'
                plans = read(stem.with_suffix('.json'))['plans']
                if len(plans)<5 or 'horizon' not in plans[4]:
                    continue
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
                    z = {k:data[k] for k in ('ticks','observed','actions','goal','paddle')}
                row = dict(split=s,case=i)
                for name,method in [('logged',search.Strategy),('more_reviews',MoreReviews),('all_initial',Untrimmed)]:
                    events = history(cache,z,plans,4)
                    with patch.object(planner,'Strategy',method):
                        p = planner.plan(z['observed'][4],z['goal'],1,models,layout,'full',events)
                    if name=='logged':
                        original = dict(plans[4])
                        original.pop('planning_ms')
                        check(p,original,'recorded fifth search')
                    row[name] = dict(**available(p,z['goal']),changed=p['commands']!=plans[4]['commands'])
                rows.append(row)
    finally:
        cache['engine'].close()
    counts = {}
    for field in ('logged','more_reviews','all_initial'):
        counts[field] = dict(proposed=sum(r[field]['proposed'] for r in rows),
            any_hit=sum(r[field]['hit'] for r in rows),
            chosen_hit=sum(r[field]['selected_mm'] is not None and r[field]['selected_mm']<=10. for r in rows),
            changed=sum(r[field]['changed'] for r in rows),
            new=sum(r[field]['hit'] and not r['logged']['hit'] for r in rows),
            lost=sum(r['logged']['hit'] and not r[field]['hit'] for r in rows))
    info = dict(model=digest(robot.MODEL),searches=len(rows),counts=counts,cases=rows)
    if publish:
        save(out,info)
    else:
        compare(info,read(out),'late review')
    print(len(rows),counts)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
