"""V100 · Four held-out shape orbits, familiar qualification shapes, disjoint resets."""
from pathlib import Path

import numpy as np

from lateral_lab import robot as v96
from lateral_lab.robot import (BUDGET,PRIOR,EVENT,VIABILITY,HARD,UNIFORM,POLICY,
                               TERMINAL,ONSET,PREVIOUS,FAMILIES,offsets,orbit,resets)
from unified_lab.shapes import normal

ROOT = Path(__file__).resolve().parents[1]/'reference/tandem'
FROZEN = v96.WORLD
WORLD = ROOT/'world/weights.npz'
SEED = v96.MODEL
MODEL = ROOT/'learning/weights.npz'
BLOCKS = {'paired': (100061,27,('v46','full')),
          'ablate': (100071,3,('nosecond','nojoint','noworld','nolearn','full'))}
QUALIFY = {'gate': (100051,3,('v46','full'))}
NOVEL = (
    ((0,0),(0,1),(1,1),(1,2),(2,2)),
    ((0,0),(0,1),(0,2),(0,3),(1,0),(1,3)),
    ((0,1),(1,0),(1,1),(1,2),(2,2),(2,3),(3,2)),
    ((0,0),(0,1),(1,1),(1,2),(1,3),(2,0),(2,1)),
)
SCENES = ((.249,(111,2,10)),(.449,(112,4,54)),(.329,(113,9,2)),(.399,(114,11,4)))
SHAPES = v96.SHAPES+NOVEL


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v96.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.15,'east':.15}.get(split,0.)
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
    if len({min(orbit(s)) for s in SHAPES})!=115 or any(
            normal([(-x,-y) for x,y in s])==s for s in NOVEL):
        raise ValueError('Repeated or rotationally ambiguous target')
    return v96.independence(('v100_gate',protocol,QUALIFY),('v100',protocol,BLOCKS))
