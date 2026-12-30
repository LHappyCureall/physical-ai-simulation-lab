"""V144. Hold the realized first push fixed across all arms for each layout."""
from pathlib import Path
import numpy as np

from phase_lab import robot as v140
from pivot_lab import robot as v136
from pivot_lab.robot import v132, SPIN as SPIN135, POLICY134, LATERAL
from focus_lab.robot import v128, TAIL, ACTOR
from descent_lab.robot import (
    v96,v100,v104,v108,v112,v116,v120,v124, FAMILIES, offsets, resets,
    BUDGET,PRIOR,EVENT,VIABILITY,HARD,UNIFORM,POLICY,TERMINAL,ONSET,PREVIOUS,
    FROZEN,BASEGEN,SECOND,WORLD,SEED,MODEL,REACH,LIFT,VALUE,TIP,EARLY,REGRESS,
    LEARN,SWEEP,CONTROL,SHAPES)

ROOT = Path(__file__).resolve().parents[1]/'reference/brake'
SPIN = ROOT/'world/weights.npz'
CONTACT,RISK,SAFE,SPIN139 = v140.CONTACT,v140.RISK,v140.SAFE,v140.SPIN
UTILITY = ROOT/'policy/weights.npz'
BRAKE = ROOT/'stop/weights.npz'
PAIR = ('v140','full')
CONTROLS = ('nobrake','norl','nospin','norecover','full')
BLOCKS = {'paired': (144061,27,PAIR), 'ablate': (144071,3,CONTROLS)}
QUALIFY = {'gate': (144051,3,PAIR)}
SCENES = ((.269,(107,2,9)),(.455,(104,54,4)),(.343,(111,10,2)),(.392,(105,4,11)))


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    if block=='smoke':
        _,splits,generate = v140.protocol('paired')
        return PAIR,splits,generate
    if block=='deploy':
        _,splits,generate = protocol('gate')
        return ('v46','full'),splits,generate
    seed,count,modes = {**BLOCKS,**QUALIFY}[block]
    scenes = v140.SCENES if block=='gate' else SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.10,'east':.10}.get(split,0.)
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
                            ('v132_gate',v132.protocol,v132.QUALIFY),('v132',v132.protocol,v132.BLOCKS),
                            ('v136_gate',v136.protocol,v136.QUALIFY),('v136',v136.protocol,v136.BLOCKS),
                            ('v140_gate',v140.protocol,v140.QUALIFY),('v140',v140.protocol,v140.BLOCKS),
                            ('v144_gate',protocol,QUALIFY),('v144',protocol,BLOCKS))
