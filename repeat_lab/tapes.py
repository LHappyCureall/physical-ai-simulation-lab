"""Generate once, then issue identical articulation position targets every tick."""
import json
import os
from pathlib import Path
import numpy as np
from object_lab.arm import PropertyBench
from pose_lab.arm import Trace, _save
from brake_lab import robot
from .reset import capture, restore


class Tape(Trace):
    def step(self, target, phase):
        super().step(target, phase)
        self.frames.setdefault('drive', []).append(self.bench.cmd.copy())


def replay(b, targets):
    tape = Trace(b,False)
    for cmd in targets:
        b.cmd[:] = cmd
        b.arm.set_dof_position_targets(b.cmd,b.idx)
        b.world.step(render=False)
        pairs,hand = b.impulses()
        tape.frames['contact'].append(pairs)
        tape.frames['paddle'].append(hand)
        tape.frames.setdefault('drive',[]).append(b.arm.get_dof_position_targets().copy())
        tape.frames['phase'].append(0)
        tape.sample()
    return tape.frames


def run(args):
    split = args.split
    rows = robot.protocol('ablate')[2](split)
    b = PropertyBench(args.out,6,rows[0][0],robot.arm_layout(split,'ablate'),rows[0][2],False)
    modes = ['direct','isolated','isolated','direct','direct','isolated']
    for i,(initial,goal,props) in enumerate(rows[:args.count]):
        src = robot.ROOT/'ablate'/split/f'full-{i:03d}.json'
        commands = np.array(json.loads(src.read_text())['actions'][:2])
        b.configure(initial,goal,props)
        Trace(b,False).stroke(commands[0])
        snap = capture(b)
        live = Tape(b,False)
        live.stroke(commands[1])
        targets = live.frames['drive']
        records,starts = [live.frames],[snap]
        for variant in modes:
            b.configure(initial,goal,props)
            starts.append(restore(b,snap,separate=variant=='isolated'))
            records.append(replay(b,targets))
        data = {'init_'+k:np.stack([s[k] for s in starts]) for k in snap}
        data.update({k:np.stack([r[k] for r in records])
                     for k in ('state','q','contact','paddle','drive','tcp')})
        np.savez_compressed(args.out/f'tape-{i:03d}.npz',**data,phase=live.frames['phase'],
                            commands=commands,initial=initial,goal=goal,props=props)
        print('[Tape]',split,i,len(targets),flush=True)
    _save(args.out/'manifest.json',dict(split=split,hz=240,order=['live',*modes],
          isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))
