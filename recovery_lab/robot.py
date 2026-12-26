"""Fixed V88 unseen-shape benchmark schedules."""
from pathlib import Path

import numpy as np
from spatial_lab.robot import robot as resets
from passage_lab.robot import BUDGET, PRIOR, EVENT, VIABILITY, HARD, UNIFORM, MODEL as POLICY
from terminal_lab.robot import MODEL as TERMINAL, ONSET
from budget_lab import robot as v60
from budget_lab.robot import MODEL as PREVIOUS
from clearance_lab import robot as v64
from fork_lab import robot as v68
from cycle_lab import robot as v72
from stage_lab import robot as v76
from drive_lab import robot as v80
from bound_lab import robot as v84
from unified_lab.shapes import catalog,offsets,orbit

ROOT = Path(__file__).resolve().parents[1]/'reference/recovery'
DRIVE = v84.DRIVE
SAFETY = ROOT/'risk/weights.npz'
CLEARANCE = v64.MODEL
FORK = v68.MODEL
WORLD = ROOT/'world/weights.npz'
LIBRARY = v72.LIBRARY
SEED = v84.MODEL
MODEL = ROOT/'learning/weights.npz'
FAMILIES = ('low','high','west','east')
BLOCKS = {'paired': (88061,27,('v46','full')),
          'ablate': (88071,3,('nosafe','noworld','nolearn','norecover','full'))}
QUALIFY = {'gate': (88051,3,('v46','full'))}
NOVEL = (
    ((0,0),(0,1),(0,2),(1,0),(1,1),(2,0)),
    ((0,0),(0,1),(1,1),(1,2),(2,0),(2,1)),
    ((0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,1)),
    ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,2)),
)
SCENES = ((.215,(99,2,10)),(.465,(100,4,54)),(.295,(101,9,2)),(.395,(102,11,4)))


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets((catalog()+v60.NOVEL+v64.NOVEL+v68.NOVEL+v72.NOVEL+v76.NOVEL+v80.NOVEL+v84.NOVEL+NOVEL)[i]) for i in ids)


def protocol(block):
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v84.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.13,'east':.13}.get(split,0.)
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

    if len(catalog())!=71 or len({min(orbit(s)) for s in catalog()+v60.NOVEL+v64.NOVEL+v68.NOVEL+v72.NOVEL+v76.NOVEL+v80.NOVEL+v84.NOVEL+NOVEL})!=103:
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
    predecessor = SimpleNamespace(protocol=lambda b:packed(b,v68))
    cycle = SimpleNamespace(protocol=lambda b:packed(b,v72))
    stage = SimpleNamespace(protocol=lambda b:packed(b,v76))
    drive = SimpleNamespace(protocol=lambda b:packed(b,v80))
    current = SimpleNamespace(protocol=lambda b:packed(b,SimpleNamespace(protocol=protocol)))
    return check(('v48',v48,v48.BLOCKS),('v49',v49,v49.PHASES),
                 ('v50',v52,v52.ADAPT),('v52',v52,v52.BLOCKS),
                 ('v55',old,old.ADAPT),('v55_gate',old,old.QUALIFY),('v56',old,old.BLOCKS),
                 ('v59',previous,v60.ADAPT),('v59_gate',previous,v60.QUALIFY),('v60',previous,v60.BLOCKS),
                 ('v63',last,v64.ADAPT),('v63_gate',last,v64.QUALIFY),('v64',last,v64.BLOCKS),
                 ('v67',predecessor,v68.ADAPT),('v67_gate',predecessor,v68.QUALIFY),('v68',predecessor,v68.BLOCKS),
                 ('v71',cycle,v72.ADAPT),('v71_gate',cycle,v72.QUALIFY),('v72',cycle,v72.BLOCKS),
                 ('v75',stage,v76.ADAPT),('v75_gate',stage,v76.QUALIFY),('v76',stage,v76.BLOCKS),
                 ('v79',drive,v80.ADAPT),('v79_gate',drive,v80.QUALIFY),('v80',drive,v80.BLOCKS),
                 ('v84',SimpleNamespace(protocol=lambda b:packed(b,v84)),v84.BLOCKS),
                 ('v88_gate',current,QUALIFY),('v88',current,BLOCKS))
