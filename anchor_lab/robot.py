"""V108. Independent resets and new scene combinations with familiar shape families."""
from pathlib import Path

import numpy as np

from lateral_lab import robot as v96
from lateral_lab.robot import (BUDGET,PRIOR,EVENT,VIABILITY,HARD,UNIFORM,POLICY,
                               TERMINAL,ONSET,PREVIOUS,FAMILIES,offsets,orbit,resets)
from tandem_lab import robot as v100
from vector_lab import robot as v104

ROOT = Path(__file__).resolve().parents[1]/'reference/anchor'
FROZEN = v104.WORLD
BASEGEN = v104.MODEL
SECOND = v100.MODEL
WORLD = ROOT/'world/weights.npz'
SEED = v96.MODEL
MODEL = ROOT/'learning/weights.npz'
CONTROL = MODEL.with_name('control.npz')
BLOCKS = {'paired': (108061,27,('v46','full')),
          'ablate': (108071,3,('nofallback','norl','noworld','fixed','full'))}
QUALIFY = {'gate': (108051,3,('v46','full'))}
SCENES = ((.234,(104,2,54)),(.442,(99,4,10)),(.321,(101,9,4)),(.402,(109,11,2)))
SHAPES = v100.SHAPES


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v104.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.145,'east':.145}.get(split,0.)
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
                            ('v108_gate',protocol,QUALIFY),('v108',protocol,BLOCKS))
