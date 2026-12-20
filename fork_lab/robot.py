"""Fixed V67 acquisition and V68 unseen-shape benchmark schedules."""
from pathlib import Path

import numpy as np
from spatial_lab.robot import robot as resets
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY
from terminal_lab.robot import MODEL as TERMINAL, ONSET
from budget_lab import robot as v60
from budget_lab.robot import MODEL as PREVIOUS
from clearance_lab import robot as v64
from unified_lab.shapes import catalog,offsets,orbit

ROOT = Path(__file__).resolve().parents[1]/'reference/fork'
CLEARANCE = v64.MODEL
ROTATION = ROOT/'rotation/weights.npz'
SEED = ROOT/'learning/seed/weights.npz'
MODEL = ROOT/'learning/round2/weights.npz'
FAMILIES = ('low','high','west','east')
BLOCKS = {'paired': (68061,27,('v46','full')),
          'ablate': (68071,3,('nofork','norotation','nolearn','noadapt','full'))}
ADAPT = {'round1': (67061,8,('explore',)), 'round2': (67071,8,('explore',))}
QUALIFY = {'qualify': (67081,6,('v46','full'))}
# The four new shapes are held out from training, including reflections.
NOVEL = (
    ((0,0),(0,1),(0,2),(0,3),(1,1),(1,3),(1,4)),
    ((0,1),(1,0),(1,1),(1,2),(1,3),(1,4),(2,2)),
    ((0,0),(0,1),(1,1),(1,2),(1,3),(1,4),(2,2)),
    ((0,0),(0,1),(0,2),(1,2),(2,2),(3,2),(3,3)),
)
SCENES = {
    'round1': ((.202,(75,3,11)),(.474,(76,6,14))),
    'round2': ((.231,(77,4,16)),(.433,(78,1,5))),
    'qualify': ((.212,(75,11,13)),(.451,(78,2,4))),
    'test': ((.193,(79,2,10)),(.471,(80,4,54)),(.272,(81,9,2)),(.394,(82,11,4)))}


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets((catalog()+v60.NOVEL+v64.NOVEL+NOVEL)[i]) for i in ids)


def protocol(block):
    seed,count,modes = {**ADAPT,**QUALIFY,**BLOCKS}[block]
    scenes = SCENES['test' if block in BLOCKS else block]
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.135,'east':.135}.get(split,0.)
        if a:
            c,s = np.cos(a),np.sin(a)
            rot = np.array([[c,s],[-s,c]])
            for pose,goal,_ in rows:
                pivot = pose[0,:2]
                pose[1:,:2] = pivot+(pose[1:,:2]-pivot)@rot
                goal[:] = pivot+(goal-pivot)@rot
        return rows
    return modes,splits,generate


def independence():
    from terminal_lab import robot as old
    from passage_lab.score import independence as check
    from return_lab import robot as v48
    from discovery_lab import robot as v49
    from continual_lab import robot as v52
    from types import SimpleNamespace

    if len(catalog())!=71 or len({min(orbit(s)) for s in catalog()+v60.NOVEL+v64.NOVEL+NOVEL})!=83:
        raise ValueError('A held-out target belongs to an earlier orbit')
    # The legacy checker iterates over two streams. Present both additional
    # families to it under separate aliases so all comparisons use one seen set.
    def packed(block,module):
        _,splits,source = module.protocol(block)
        def rows(key):
            return sum((source(s) for s in splits if FAMILIES.index(s)%2==FAMILIES.index(key)),[])
        return None,None,rows
    previous = SimpleNamespace(protocol=lambda b:packed(b,v60))
    last = SimpleNamespace(protocol=lambda b:packed(b,v64))
    current = SimpleNamespace(protocol=lambda b:packed(b,SimpleNamespace(protocol=protocol)))
    return check(('v48',v48,v48.BLOCKS),('v49',v49,v49.PHASES),
                 ('v50',v52,v52.ADAPT),('v52',v52,v52.BLOCKS),
                 ('v55',old,old.ADAPT),('v55_gate',old,old.QUALIFY),('v56',old,old.BLOCKS),
                 ('v59',previous,v60.ADAPT),('v59_gate',previous,v60.QUALIFY),('v60',previous,v60.BLOCKS),
                 ('v63',last,v64.ADAPT),('v63_gate',last,v64.QUALIFY),('v64',last,v64.BLOCKS),
                 ('v67',current,ADAPT),('v67_gate',current,QUALIFY),('v68',current,BLOCKS))
