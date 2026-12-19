"""One second of implicit contact with a moving kinematic Franka tool."""
import numpy as np
import torch
from pose_lab.protocol import path
from recursive_lab.model import inputs,network,poses
from .engine import Engine


@torch.no_grad()
def predict(s,cmd,layout,z,w,mode='adaptive'):
    if not len(s) or cmd.shape!=(len(s),5) or not np.isfinite(cmd).all():
        raise ValueError('Expected one finite stroke per world')
    torch.set_num_threads(1)
    state,shape = inputs(s,layout,z)
    sim = Engine(len(layout),'cpu',torch.float64,hand=True)
    net = network(w) if w is not None else None
    force = torch.zeros_like(state[0])
    curve = torch.tensor(path(cmd[:,None],np.arange(61)[None]/60.),dtype=torch.float64)
    for k in range(60):
        tool = curve[:,k],60.*(curve[:,k+1]-curve[:,k])
        state = sim.step(state,force,shape,net,mode=mode,tool=tool)
    out = poses(state[0].numpy(),state[1].numpy())
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite paddle forecast')
    return out
