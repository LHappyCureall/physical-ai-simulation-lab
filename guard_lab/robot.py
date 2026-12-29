"""V124. Independent resets and new scene combinations with familiar shape families."""
from pathlib import Path

import numpy as np

from lateral_lab import robot as v96
from lateral_lab.robot import (BUDGET,PRIOR,EVENT,VIABILITY,HARD,UNIFORM,POLICY,
                               TERMINAL,ONSET,PREVIOUS,FAMILIES,offsets,orbit,resets)
from tandem_lab import robot as v100
from vector_lab import robot as v104
from anchor_lab import robot as v108

from rescue_lab import robot as v112

from reserve_lab import robot as v116

from finale_lab import robot as v120

ROOT = Path(__file__).resolve().parents[1]/'reference/guard'
FROZEN = v120.WORLD
BASEGEN = v108.MODEL
SECOND = v100.MODEL
WORLD = ROOT/'world/weights.npz'
SEED = v96.MODEL
MODEL = v112.MODEL
REACH = v116.REACH
LIFT = v116.LIFT
VALUE = v120.VALUE
TIP = v120.TIP
EARLY = ROOT/'learning/weights.npz'
REGRESS = ROOT/'learning/control.npz'
CONTROL = MODEL.with_name('control.npz')
BLOCKS = {'paired': (124061,27,('v120','full')),
          'ablate': (124071,3,('noearly','nopair','nospin','fixed','full'))}
QUALIFY = {'gate': (124051,3,('v120','full'))}
SCENES = ((.253,(107,4,10)),(.456,(100,2,54)),(.341,(105,9,4)),(.393,(103,11,2)))
SHAPES = v100.SHAPES


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    if block=='deploy':
        _,splits,generate = protocol('gate')
        return ('v46','full'),splits,generate
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v120.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.14,'east':.14}.get(split,0.)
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
    return v96.independence(('v100_gate',v100.protocol,v100.QUALIFY),
                            ('v100',v100.protocol,v100.BLOCKS),
                            ('v104_gate',v104.protocol,v104.QUALIFY),('v104',v104.protocol,v104.BLOCKS),
                            ('v108_gate',v108.protocol,v108.QUALIFY),('v108',v108.protocol,v108.BLOCKS),
                            ('v112_gate',v112.protocol,v112.QUALIFY),('v112',v112.protocol,v112.BLOCKS),
                            ('v116_gate',v116.protocol,v116.QUALIFY),('v116',v116.protocol,v116.BLOCKS),
                            ('v120_gate',v120.protocol,v120.QUALIFY),('v120',v120.protocol,v120.BLOCKS),
                            ('v124_gate',protocol,QUALIFY),('v124',protocol,BLOCKS))
