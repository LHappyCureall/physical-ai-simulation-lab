"""V145. Rebuild the simulation at the USD initial state before checkpoint writes."""
import os
from pathlib import Path
import numpy as np
from .reset import restore


def rebuild(b):
    # An Isaac World reset invalidates ALL tensor and contact views.
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Usd
    ctx = omni.usd.get_context()
    parts = {p.GetName():str(p.GetPath()) for p in
             Usd.PrimRange(ctx.get_stage().GetPrimAtPath('/World/Franka'))}
    order = list(b.arm.shared_metatype.dof_names)
    b.arm = b.pair = b.bodies = b.sim = None
    b.world.reset()
    b.sim = tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id(),backend='physx')
    b.sim.set_subspace_roots('/')
    b.arm = b.sim.create_articulation_view(parts['panda_link0'])
    b.bodies = b.sim.create_rigid_body_view('/World/Body_*')
    paths = [f'/World/Body_{i}' for i in range(3)]
    filters = [[paths[j] for j in row]+[parts['panda_hand']] for row in b.neighbors]
    b.pair = b.sim.create_rigid_contact_view(paths, filters)
    if (order!=list(b.arm.shared_metatype.dof_names) or b.arm.count!=1
            or b.arm.shared_metatype.link_names[b.hand]!='panda_hand'
            or b.pair.filter_count!=3):
        raise RuntimeError('Changed hand, joints or filters')
    np.testing.assert_array_equal(b.ids,[paths.index(p) for p in b.bodies.prim_paths])
    np.testing.assert_array_equal(b.sensor,[paths.index(p) for p in b.pair.sensor_paths])


def restart(b,initial,goal,props,snapshot):
    rebuild(b)
    measured = b.configure(initial,goal,props)
    return measured,restore(b,snapshot,separate=False)


def run(args):
    from object_lab.arm import PropertyBench
    from pose_lab.arm import _save
    from brake_lab import robot
    from .tapes import replay
    split = args.split
    rows = robot.protocol('ablate')[2](split)
    src = args.out.parent.parent/'tapes'/split
    b = PropertyBench(args.out,6,rows[0][0],robot.arm_layout(split,'ablate'),rows[0][2],False)
    for i,(initial,goal,props) in enumerate(rows[:args.count]):
        with np.load(src/f'tape-{i:03d}.npz') as data:
            snap = {k[5:]:data[k][0] for k in data.files if k.startswith('init_')}
            tape = data['drive'][0]
        starts,logs = [],[]
        for j in range(3):
            _,got = restart(b,initial,goal,props,snap)
            starts.append(got)
            logs.append(replay(b,tape))
        data = {'init_'+k:np.stack([s[k] for s in starts]) for k in snap}
        data.update({k:np.stack([r[k] for r in logs])
                     for k in ('state','q','contact','paddle','drive','tcp')})
        np.savez_compressed(args.out/f'cold-{i:03d}.npz',**data)
        print('[Cold]',split,i,np.max(np.abs(data['state'][1:]-data['state'][0])),flush=True)
    _save(args.out/'manifest.json',dict(split=split,hz=240,order=['cold']*3,
          isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))
