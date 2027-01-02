"""V176. Rebuild PhysX around one realized probe across all arms for each layout."""
from pathlib import Path
import numpy as np

from pulse_lab import robot as v172
from carry_lab import robot as v168
from evidence_lab import robot as v164
from choice_lab import robot as v160
from steady_lab import robot as v156
from belief_lab import robot as v152
from repeat_lab import robot as v148
from brake_lab import robot as v144
from brake_lab.robot import (v96,v100,v104,v108,v112,v116,v120,v124,v128,v132,v136,v140,
    BUDGET,PRIOR,EVENT,UNIFORM,FAMILIES,offsets,resets,SHAPES,MODEL,SPIN as SPIN142)
ROOT = Path(__file__).resolve().parents[1]/'reference/regain'
SPIN = ROOT/'world/weights.npz'
BRIDGE = v168.BRIDGE
SPIN171 = v172.SPIN
SPIN167 = v168.SPIN
SPIN163 = v164.SPIN
AXES = v168.AXES
SPIN159 = v160.SPIN
SPIN155 = v156.SPIN
SPIN148 = v148.SPIN
SPIN150 = v152.SPIN
RETURNS = ROOT/'returns/weights.npz'
JOINT = v152.JOINT
VISION = v156.ROOT/'vision/weights.npz'
PAIR = ('v148','full')
TRIO = ('v148','v172','full')
CONTROLS = ('v172','norepeat','norunout','norl','noside','nospin','full','twin')
BLOCKS = {'paired': (176061,27,TRIO), 'ablate': (176071,3,CONTROLS)}
QUALIFY = {'gate': (176051,6,PAIR)}
DEPLOY = {'deploy': (176081,3,('auto',))}
SCENES = ((.274,(110,11,4)),(.454,(113,54,10)),(.348,(108,9,2)),(.402,(112,4,54)))


def order(modes,split,case):
    # Counterbalance warm cache and time effects. 'twin' repeats full with a new reset.
    shift = (FAMILIES.index(split)*3+case)%len(modes)
    return modes[shift:]+modes[:shift]


def arm_layout(split,block='paired'):
    ids = protocol(block)[1][split][3]
    return tuple(offsets(SHAPES[i]) for i in ids)


def protocol(block):
    if block=='smoke':
        _,splits,generate = v172.protocol('paired')
        return PAIR,splits,generate
    seed,count,modes = {**BLOCKS,**QUALIFY,**DEPLOY}[block]
    scenes = SCENES
    splits = {FAMILIES[i]:(seed+i+1,count,*scene) for i,scene in enumerate(scenes)}

    def generate(split):
        rows = resets(split,splits=splits)
        # Rotate the two extra lanes in opposite directions about the target.
        a = {'west':-.095,'east':.095}.get(split,0.)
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
                            ('v144_gate',v144.protocol,v144.QUALIFY),('v144',v144.protocol,v144.BLOCKS),
                            ('v148_gate',v148.protocol,v148.QUALIFY),('v148',v148.protocol,v148.BLOCKS),
                            ('v152_gate',v152.protocol,v152.QUALIFY),('v152',v152.protocol,v152.BLOCKS),
                            ('v156_gate',v156.protocol,v156.QUALIFY),('v156',v156.protocol,v156.BLOCKS),
                            ('v156_deploy',v156.protocol,v156.DEPLOY),
                            ('v160_gate',v160.protocol,v160.QUALIFY),('v160',v160.protocol,v160.BLOCKS),
                            ('v160_deploy',v160.protocol,v160.DEPLOY),
                            ('v164_gate',v164.protocol,v164.QUALIFY),('v164',v164.protocol,v164.BLOCKS),
                            ('v164_deploy',v164.protocol,v164.DEPLOY),
                            ('v168_gate',v168.protocol,v168.QUALIFY),('v168',v168.protocol,v168.BLOCKS),
                            ('v168_deploy',v168.protocol,v168.DEPLOY),
                            ('v172_gate',v172.protocol,v172.QUALIFY),('v172',v172.protocol,v172.BLOCKS),
                            ('v172_deploy',v172.protocol,v172.DEPLOY),
                            ('v176_gate',protocol,QUALIFY),('v176',protocol,BLOCKS),
                            ('v176_deploy',protocol,DEPLOY))
