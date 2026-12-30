"""Restore explicit PhysX and controller state, with an optional contact-free interlude."""
import numpy as np


def capture(b):
    a = b.arm
    return dict(state=b.state().copy(), q=b.q.copy(), command=b.cmd.copy(),
                joints=a.get_dof_positions().copy(), rates=a.get_dof_velocities().copy(),
                drive=a.get_dof_position_targets().copy(), speed=a.get_dof_velocity_targets().copy(),
                masses=b.bodies.get_masses().copy(), inertias=b.bodies.get_inertias().copy(),
                friction=b.friction.copy())


def restore(b, snap, *, separate=True):
    """Only at a parked checkpoint. No steps between final writes and verification."""
    a = b.arm
    indices = np.arange(3, dtype=np.uint32)
    if separate:
        # Break every table manifold, with identical pose/order independent of the suffix.
        clear = np.zeros((3, 7), np.float32)
        clear[:, 0] = [.36, .53, .70]
        clear[:, 1:3] = [.28, .35]
        clear[:, 6] = 1.
        b.bodies.set_transforms(clear[b.ids], indices)
        b.bodies.set_velocities(np.zeros((3,6),np.float32), indices)
        for _ in range(4):
            b.world.step(render=False)
            if any(np.any(force) for force in b.impulses()):
                raise ValueError('Object or paddle contact during separation')
    b.bodies.set_masses(snap['masses'].copy(), indices)
    b.bodies.set_inertias(snap['inertias'].copy(), indices)
    state = snap['state'][b.ids]
    b.bodies.set_transforms(state[:, :7].copy(), indices)
    b.bodies.set_velocities(state[:, 7:].copy(), indices)
    b.q = snap['q'].copy()
    b.cmd[:] = snap['command']
    a.set_dof_positions(snap['joints'].copy(), b.idx)
    a.set_dof_velocities(snap['rates'].copy(), b.idx)
    a.set_dof_position_targets(snap['drive'].copy(), b.idx)
    a.set_dof_velocity_targets(snap['speed'].copy(), b.idx)
    got = capture(b)
    verify(snap,got)
    return got


def verify(snap,got):
    if set(snap)!=set(got) or len(snap)!=10:
        raise ValueError('Incomplete state')
    err = {}
    for k,v in snap.items():
        if v.shape != got[k].shape or not np.isfinite(v).all() or not np.isfinite(got[k]).all():
            raise ValueError('Bad checkpoint '+k)
        d = float(np.max(np.abs(got[k]-v)))
        tol = {'state':1.e-5,'inertias':1.e-9,'joints':1.e-6,'rates':1.e-6}.get(k,0.)
        if d>tol:
            raise ValueError(f'Readback mismatch {k} {d}')
        err[k] = d
    return err
