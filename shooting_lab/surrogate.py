"""Differentiable settled-stroke model for planar MPC, with a shared contact edge."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from pose_lab.geometry import CELL
from coupled_lab.planner import PROB


def planar(pose):
    matrix = Rotation.from_quat(pose[..., 3:7].reshape(-1, 4)).as_matrix()
    yaw = np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0]).reshape(pose.shape[:-1])
    return np.concatenate((pose[..., :2], yaw[..., None]), axis=-1)


def pack_layout(layout):
    return np.stack([np.pad(x, ((0, 7-len(x)), (0, 0)), mode='edge') for x in layout])


def world_tiles(cells, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y = cells.unbind(-1)
    return torch.stack((x*c-y*s, x*s+y*c), -1)


def mlp(n, out):
    return nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, out))


class Stroke(nn.Module):
    """Predict one settled (x,y,yaw) per body. The tool drives body zero."""
    def __init__(self):
        super().__init__()
        self.free = mlp(5+2+21+2, 3)
        self.edge = mlp(2+3+2+2+2+2, 6)
        self.register_buffer('samples', torch.linspace(-.026, .026, 7).view(1, 1, 7, 1))
        self.register_buffer('phase', torch.tensor([.35, .65, 1.]).view(1, 3, 1))
        self.register_buffer('scale', torch.tensor([.02, .02, .65]))

    def forward(self, s, u, cells, z):
        """All worlds flattened. z holds target mass and friction in normalized units."""
        xy = s[:, 0, :2]
        yaw = s[:, :, 2:3]
        centers = world_tiles(cells, yaw)
        extent = .5*CELL*(yaw.cos().abs()+yaw.sin().abs())
        approach = u[:, :2]-xy
        finish = u[:, 2:4]-xy
        line = approach[:, None]+(finish-approach)[:, None]*self.phase
        gap = (line[:, :, 1:, None]+self.samples-centers[:, :1, None, :, 1]).abs()-extent[:, :1, None]
        back = centers[:, :1, None, :, 0]-extent[:, :1, None]+2.*gap.relu()
        reach = (line[:, :, :1]+.012-back.amin(-1))/.05
        code = torch.cat((approach/.05, finish/.05, (u[:, 4:]-.4)/.06, z,
                          reach.flatten(1).clamp(-2., 2.), yaw[:, 0].cos(), yaw[:, 0].sin()), -1)
        nominal = .05*reach[:, -1].amax(-1, keepdim=True).relu()
        zero = torch.zeros_like(nominal)
        delta = torch.cat((nominal, zero, zero), -1)+self.scale*self.free(code)
        # Each edge can redistribute target motion and rotate both pieces.
        rel = s[:, 1:, :2]-xy[:, None]
        moved = world_tiles(cells[:, :1], yaw[:, :1]+delta[:, None, 2:])
        disp = rel-delta[:, None, :2]
        pair = disp[:, :, None, None]+centers[:, 1:, :, None]-moved[:, :, None]
        distance = (pair.square().sum(-1)+1.e-10).sqrt().amin((-1, -2))[..., None]
        overlap = (.029-distance)/.013
        expand = lambda a: a[:, None].expand(-1, 2, -1)
        direction = disp/(disp.square().sum(-1, keepdim=True)+1.e-8).sqrt()
        heading = yaw[:, 1:]-yaw[:, :1]
        features = torch.cat((rel/.12, expand(delta/self.scale), disp/.07, direction,
                              heading.cos(), heading.sin(), overlap, overlap.relu()), -1)
        correction = self.edge(features)*torch.sigmoid(3.*overlap+1.2)
        primary = delta+self.scale*correction[..., :3].sum(1)
        secondary = correction[..., 3:]*self.scale
        return s+torch.cat((primary[:, None], secondary), 1)


def network(weights):
    net = Stroke()
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items() if not k.startswith('_')})
    return net.requires_grad_(False).eval()


def radius_features(first, start):
    """Five-scenario RMS, predicted motion and neighbor interaction scale, in mm."""
    target = first[:, :, 0, :2]
    delta = target-target[:, :1]
    sigma2 = (delta**2).sum(-1)@PROB
    distance2 = ((target[:, 0]-start[:, 0, :2])**2).sum(-1)
    drift2 = ((first[:, :, 1:, :2]-start[:, None, 1:, :2])**2).sum(-1).max((1, 2))
    return 1000.*np.sqrt(.003**2+sigma2+.0036*distance2+.04*drift2)
