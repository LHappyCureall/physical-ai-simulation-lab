"""V132. Hold the realized first push fixed across all arms for each layout."""
from pathlib import Path
import numpy as np

from descent_lab import robot as v128
from descent_lab.robot import (
    v96,v100,v104,v108,v112,v116,v120,v124, FAMILIES, offsets, resets,
    BUDGET,PRIOR,EVENT,VIABILITY,HARD,UNIFORM,POLICY,TERMINAL,ONSET,PREVIOUS,
    FROZEN,BASEGEN,SECOND,WORLD,SEED,MODEL,REACH,LIFT,VALUE,TIP,EARLY,REGRESS,
    LEARN,SWEEP,CONTROL,SHAPES)

ROOT = Path(__file__).resolve().parents[1]/'reference/focus'
TAIL = ROOT/'world/weights.npz'
ACTOR = ROOT/'learning/weights.npz'
PAIR = ('v128','full')
CONTROLS = ('nosync','nofast','noview','noservo','notail','nolearn','full')
BLOCKS = {'paired': (132061,27,PAIR), 'ablate': (132071,3,CONTROLS)}
QUALIFY = {'gate': (132051,3,PAIR)}
SCENES = ((.257,(105,9,10)),(.459,(108,4,2)),(.335,(107,2,4)),(.398,(103,11,54)))


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    if block=='smoke':
        _,splits,generate = v128.protocol('paired')
        return PAIR,splits,generate
    if block=='deploy':
        _,splits,generate = protocol('gate')
        return ('v46','full'),splits,generate
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v128.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.11,'east':.11}.get(split,0.)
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
                            ('v124_gate',v124.protocol,v124.QUALIFY),('v124',v124.protocol,v124.BLOCKS),
                            ('v128_gate',v128.protocol,v128.QUALIFY),('v128',v128.protocol,v128.BLOCKS),
                            ('v132_gate',protocol,QUALIFY),('v132',protocol,BLOCKS))
