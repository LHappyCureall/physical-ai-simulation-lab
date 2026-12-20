"""Fixed V59 acquisition and V60 unseen-shape benchmark schedules."""
from pathlib import Path

import numpy as np
from spatial_lab.robot import robot as resets
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY
from terminal_lab.robot import MODEL as TERMINAL, ONSET
from unified_lab.shapes import catalog,offsets,orbit

ROOT = Path(__file__).resolve().parents[1]/'reference/budget'
SEED = ROOT/'learning/seed/weights.npz'
MODEL = ROOT/'learning/round2/weights.npz'
FAMILIES = ('low','high','west','east')
BLOCKS = {'paired': (60061,27,('v46','full')),
          'ablate': (60071,2,('nobudget','nopolicy','noadapt','nospeed','full'))}
ADAPT = {'round1': (59061,6,('explore',)), 'round2': (59071,6,('explore',))}
QUALIFY = {'qualify': (59081,4,('v46','full'))}
# Four connected silhouettes outside the previous 71-shape library, including
# all rotations and reflections. They are used only after the policy freeze.
NOVEL = (
    ((0,0),(0,1),(0,2),(0,3),(1,0),(2,0),(2,1)),
    ((0,0),(0,1),(0,2),(1,2),(1,3),(1,4),(2,2)),
    ((0,0),(0,1),(1,1),(1,2),(2,2),(3,2),(3,3)),
    ((0,0),(0,1),(0,2),(0,3),(0,4),(1,1)),
)
SCENES = {
    'round1': ((.196,(6,11,39)),(.455,(18,3,21))),
    'round2': ((.239,(15,39,11)),(.516,(24,21,3))),
    'qualify': ((.221,(8,6,14)),(.465,(25,26,30))),
    'test': ((.182,(71,2,10)),(.482,(72,4,54)),(.262,(73,9,2)),(.396,(74,11,4)))}


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets((catalog()+NOVEL)[i]) for i in ids)


def protocol(block):
    seed,count,modes = {**ADAPT,**QUALIFY,**BLOCKS}[block]
    scenes = SCENES['test' if block in BLOCKS else block]
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.115,'east':.115}.get(split,0.)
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

    if len(catalog())!=71 or len({min(orbit(s)) for s in catalog()+NOVEL})!=75:
        raise ValueError('A held-out target belongs to an earlier orbit')
    # The legacy checker iterates over two streams. Present both additional
    # families to it under separate aliases so all comparisons use one seen set.
    def packed(block):
        _,splits,source = protocol(block)
        def rows(key):
            return sum((source(s) for s in splits if FAMILIES.index(s)%2==FAMILIES.index(key)),[])
        return None,None,rows
    current = SimpleNamespace(protocol=packed)
    return check(('v48',v48,v48.BLOCKS),('v49',v49,v49.PHASES),
                 ('v50',v52,v52.ADAPT),('v52',v52,v52.BLOCKS),
                 ('v55',old,old.ADAPT),('v55_gate',old,old.QUALIFY),('v56',old,old.BLOCKS),
                 ('v59',current,ADAPT),('v59_gate',current,QUALIFY),('v60',current,BLOCKS))
