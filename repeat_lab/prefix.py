"""Reconstruct latent contact history by executing the original prefix from a fresh world."""
import numpy as np
from .reset import capture,verify
from .cold import rebuild


def drive_probe(b,tape):
    from pose_lab.arm import Trace
    stream = Trace(b,False)
    for target in tape:
        b.cmd[:] = target
        b.arm.set_dof_position_targets(b.cmd,b.idx)
        b.world.step(render=False)
        pairs,hand = b.impulses()
        stream.frames['contact'].append(pairs)
        stream.frames['paddle'].append(hand)
        stream.frames['phase'].append(0)
        stream.sample()
    return stream.frames


def replay_probe(b,initial,goal,props,snap,prefix,*,camera):
    rebuild(b)
    measured = b.configure(initial,goal,props)
    if camera:
        b.pixels()
    f = drive_probe(b,prefix['drive'])
    if camera:
        for _ in range(3):
            b.pixels()
    # Restore the double precision IK integrator, not the float32 joint readings.
    b.q = snap['q'].copy()
    got = capture(b)
    verify(snap,got)
    for key in ('q','tcp','contact','paddle','state'):
        np.testing.assert_array_equal(f[key],prefix[key],err_msg='Prefix drift in '+key)
    for key in snap:
        np.testing.assert_array_equal(got[key],snap[key],err_msg='Post-probe drift in '+key)
    return measured,got


def run(args):
    import os
    from pathlib import Path
    from object_lab.arm import PropertyBench
    from pose_lab.arm import _save
    from brake_lab import robot
    from .tapes import Tape,replay
    split = args.split
    rows = robot.protocol('ablate')[2](split)
    src = args.out.parent.parent/'tapes'/split
    b = PropertyBench(args.out,6,rows[0][0],robot.arm_layout(split,'ablate'),rows[0][2],False)
    for i,(initial,goal,props) in enumerate(rows[:args.count]):
        with np.load(src/f'tape-{i:03d}.npz') as z:
            commands = z['commands']
        rebuild(b)
        b.configure(initial,goal,props)
        probe = Tape(b,False)
        probe.stroke(commands[0])
        snap = capture(b)
        live = Tape(b,False)
        live.stroke(commands[1])
        starts,logs = [snap],[live.frames]
        for j in range(3):
            _,got = replay_probe(b,initial,goal,props,snap,probe.frames,camera=False)
            starts.append(got)
            logs.append(replay(b,live.frames['drive']))
        data = {'init_'+k:np.stack([s[k] for s in starts]) for k in snap}
        for k in ('state','q','contact','paddle','drive','tcp'):
            data[k] = np.stack([r[k] for r in logs])
            data['prefix_'+k] = np.array(probe.frames[k])
        np.savez_compressed(args.out/f'prefix-{i:03d}.npz',**data,commands=commands)
        print('[Prefix]',split,i,np.max(np.abs(data['state'][1:]-data['state'][0])),flush=True)
    _save(args.out/'manifest.json',dict(split=split,hz=240,order=['live']+['prefix']*3,
          isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))
