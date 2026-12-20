"""Finite-horizon backward costs for approaching the target disk in the table plane."""
import numpy as np

from reach_lab import contact
from reach_lab.planner import _goal_depth

YAW = np.deg2rad(np.arange(-180, 180, 15))
ANGLES = np.abs(np.angle(np.exp(1j*(YAW[None]-YAW[:, None]))))


def yaw(q):
    x, y, z, w = q.T
    return np.arctan2(2.*(w*z+x*y), 1.-2.*(z*z+y*y))


def retreat(values, grip):
    """One backward step. Even the zero-turn predecessor is retained."""
    # An extra 15 degrees of yaw is more expensive under high friction.
    penalty = ANGLES*(.004+.002*grip)
    limit = np.deg2rad(60.-15.*grip)
    step = np.where(ANGLES <= limit+1.e-10, penalty, np.inf)
    return (values[:, None, :]+step[None]).min(axis=2)


class Field:
    """Lower-dimensional planning heuristic. Feasibility is checked with full contact solves."""
    def __init__(self, state, origin, goal, layout, left, grip):
        self.goal, self.origin = goal, origin
        self.away = contact.away_from_neighbor(state, goal)
        self.near = 1+np.linalg.norm(state[1:, :2]-goal, axis=1).argmin()
        side = np.array([-self.away[1], self.away[0]])
        self.slots = goal+np.array([[0.,0.],[.0088,0.],[.006,.006],[.006,-.006]])@np.stack((self.away,side))
        self.left, self.grip = left, grip
        # The second geometry permits an outward relocation inside the reset disk.
        # Use the same yaw and the same far body in both arrangements.
        rows = np.broadcast_to(state, (2, len(self.slots), len(YAW), 3, 7)).copy()
        quats = np.zeros((len(YAW), 4))
        quats[:, 2] = np.sin(.5*YAW)
        quats[:, 3] = np.cos(.5*YAW)
        rows[:, :, :, 0, 3:] = quats
        rows[1, :, :, self.near, :2] = origin[self.near, :2]-.017*self.away
        destinations = np.broadcast_to(self.slots[None, :, None], rows.shape[:3]+(2,))
        gap = _goal_depth(rows.reshape(-1, 3, 7), destinations.reshape(-1, 1, 2), layout)
        terminal = gap.reshape(rows.shape[:3])*1.65
        terminal[1] += .004
        self.cost = np.min(terminal, axis=0)
        for _ in range(left):
            self.cost = retreat(self.cost, grip)

    def __call__(self, poses):
        heading = yaw(poses[:, 0, 3:])
        j = ((heading+np.pi)*len(YAW)/(2*np.pi)) % len(YAW)
        lo = j.astype(int) % len(YAW)
        frac = j-np.floor(j)
        cost = (self.cost[:, lo]*(1.-frac)+self.cost[:, (lo+1)%len(YAW)]*frac).T
        dist = np.linalg.norm(poses[:, None, 0, :2]-self.slots, axis=2)
        # Invert the per-push travel limit to propagate each terminal disk backward.
        radius = self.left*(.057-.010*self.grip)
        excess = np.maximum(0., dist-radius-.006)
        expense = cost+.42*excess+.045*dist
        lateral = np.linalg.norm(poses[:, self.near, :2]-self.origin[self.near, :2], axis=1)
        error = np.linalg.norm(poses[:, 0, :2]-self.goal, axis=1)
        return np.where(error <= .009, 0., np.minimum(.028,
                        expense.min(1)+.5*np.maximum(lateral-.016, 0.)))

    def guides(self, state, geometry):
        """Shoot at intermediate centers obtained by approaching a low-cost slot from behind."""
        p = state[0, :2]
        j = int(np.rint((yaw(state[None, 0, 3:])[0]+np.pi)*len(YAW)/(2*np.pi)))%len(YAW)
        slot = self.slots[np.argmin(self.cost[:, j]+.06*np.linalg.norm(self.slots-p, axis=1))]
        direction = slot-p
        length = np.linalg.norm(direction)
        u = direction/max(length, 1.e-9)
        lateral = np.array([-u[1], u[0]])
        lateral *= np.sign(lateral@self.away)
        tail = np.minimum([.037, .052, .023], [.4*length, .53*length, .29*length])
        aims = slot-tail[:, None]*u+np.array([.012, .027, .006])[:, None]*lateral
        rays = np.repeat(aims-p, 4, axis=0)
        moves, ok = contact.rays(geometry, p, np.arctan2(rays[:, 1], rays[:, 0]),
                                 np.tile([-.021, -.008, .008, .021], 3),
                                 np.linalg.norm(rays, axis=1)+self.grip*.006)
        return moves[ok]
