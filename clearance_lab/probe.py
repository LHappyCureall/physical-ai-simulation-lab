"""V61. Screen the first descent using RGB-D tile poses and the paddle footprint."""
from copy import deepcopy

import numpy as np

from constrained_lab import planner as active
from reach_lab import contact
from spatial_lab.model import push


# Allow 4 mm descent tracking, 1 mm total collider offset and 3 mm reserve
# for registration, small roll/pitch and trajectory variation. This is an
# engineering guard for the upright tabletop, not a certified safety bound.
MARGIN = .008


def separation(geometry, starts):
    """Minimum signed separating-axis gap across the observed tiles in metres."""
    tiles,normals,half = geometry
    delta = starts[:,None,None,:]-tiles[None]
    gap = np.abs(np.einsum('rbta,bja->rbtj',delta,normals))-half[None,:,None,:]
    return gap.max(-1).min((1,2))


def options(observed, geometry, u):
    """Back off on the original ray first, then try centered forward approaches."""
    delta = u[2:4]-u[:2]
    length = np.linalg.norm(delta)
    if length <= 1.e-8:
        raise ValueError('Degenerate probe')
    direction = delta/length
    extra = .002*np.arange(1,21)
    trials = np.tile(u,(len(extra),1))
    trials[:,:2] -= extra[:,None]*direction
    # Avoid a jump in mean speed when extending the run-up. Keep the end of
    # each push between servo ticks so the lift phase is reproducible.
    duration = np.minimum(.52,u[4]*(length+extra)/length)
    trials[:,4] = (np.floor(240*duration)+.5)/240
    safe = trials[contact.screen(geometry,trials,MARGIN)]
    if len(safe):
        # Keep the shortest admissible lead and test a shorter drive too.
        candidates = np.repeat(safe[:1],3,axis=0)
        candidates[:,2:4] -= np.array([0.,.006,.012])[:,None]*direction
        return candidates[contact.screen(geometry,candidates,MARGIN)]
    # At an edge the original line may never fit. Cast new rays into the
    # observed target, still rejecting any direct paddle strike on a neighbor.
    angle = np.deg2rad(np.repeat([0.,-9.,9.],3))
    offset = np.tile([0.,-.012,.012],3)
    alt,valid = contact.rays(geometry,observed[0,:2],angle,offset,np.full(len(angle),.043))
    return alt[valid & contact.screen(geometry,alt,MARGIN)]


def evaluate(observed,goal,inferred,weights,candidates):
    """Recompute V22 spatial probes, 49-point information gain and spread."""
    latent,post = active.update([],inferred,weights)
    poses = np.repeat(observed[None],len(candidates),axis=0)
    prediction,extras = push(poses,candidates,inferred,weights,latent)
    branches = extras['hypotheses'][:,-1]
    rms = extras['rms'][:,-1,0]
    gain = active.information(active.old.context(poses,candidates,inferred),post,weights)
    aim = observed[0,:2]+(goal-observed[0,:2])/3.
    miss = np.linalg.norm(branches[:,:,0,:2]-aim,axis=-1)
    moved = np.linalg.norm(branches[:,:,1:,:2]-poses[:,None,1:,:2],axis=-1).sum(-1)
    cost = (.32*(moved@active.MIX)+.09*abs(candidates[:,1]-poses[:,0,1])
            +.05*abs(candidates[:,3]-candidates[:,1])+miss@active.MIX-.012*gain+.18*rms)
    if not np.isfinite(cost).all():
        raise ValueError('Nonfinite probe costs')
    j = int(np.argmin(cost))
    return dict(commands=[candidates[j].tolist()],predicted=[prediction[j,-1].tolist()],
                probe_gain=float(gain[j]),sigma_mm=float(rms[j]*1000),cost_m=float(cost[j]))


def safe_probe(plan,observed,goal,inferred,weights):
    """Only the first probe. Use the same inputs as the original information search."""
    out = deepcopy(plan)
    if not out['commands']:
        return out
    cmd = np.asarray(plan['commands'],float)
    if (cmd.shape!=(1,5) or observed.shape!=(3,7) or len(inferred)!=3
            or not np.isfinite(cmd).all() or not np.isfinite(observed).all()):
        raise ValueError('Expected a single probe from three registered poses')
    geometry = contact.frame(observed,inferred)
    before = float(1000*separation(geometry,cmd[:,:2])[0])
    info = dict(margin_mm=1000*MARGIN,before_mm=before,after_mm=before,
                modified=False,accepted=True,original=cmd[0].tolist(),alternatives=0)
    out['clearance'] = info
    if contact.screen(geometry,cmd,MARGIN)[0]:
        return out
    candidates = options(observed,geometry,cmd[0])
    info.update(modified=True,alternatives=len(candidates))
    if not len(candidates):
        info.update(accepted=False,after_mm=None)
        for key in ('predicted','probe_gain','sigma_mm','cost_m'):
            out.pop(key,None)
        out.update(commands=[],reason='no clear target-first probe')
        return out
    out.update(evaluate(observed,goal,inferred,weights,candidates))
    out['evaluated'] += len(candidates)
    info['after_mm'] = float(1000*separation(geometry,np.asarray(out['commands'])[:,:2])[0])
    return out
