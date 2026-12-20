"""V49 causal action-conditioned endpoint residual. Units are metres and radians."""
import numpy as np

from reach_lab.residual import apply, wrap, yaw


FEATURES = ('bias','travel','predicted_advance','side_travel','turn','lever','neighbor_motion')
WIDTH = len(FEATURES)
RIDGE = 16.
CAP = np.array([.005,.005,np.deg2rad(6.)])


def frame(command):
    v = command[2:4]-command[:2]
    travel = np.linalg.norm(v)
    if command.shape != (5,) or travel < 1.e-8 or not np.isfinite(command).all():
        raise ValueError('Expected a nonzero planar stroke')
    u = v/travel
    return np.stack([u,[-u[1],u[0]]]),travel


def features(start,command,forecast):
    """Use a push-aligned frame. No surface ID, goal, future pose or hidden property."""
    start,command,forecast = (np.asarray(a,float) for a in (start,command,forecast))
    if start.shape != (3,7) or forecast.shape != (3,7) or not np.isfinite([start,forecast]).all():
        raise ValueError('Expected finite three-body poses')
    basis,length = frame(command)
    move = forecast[:,:2]-start[:,:2]
    along,across = basis@move[0]
    turn = wrap(yaw(forecast[0])-yaw(start[0]))
    offset = basis[1]@(command[:2]-start[0,:2])
    drift = np.linalg.norm(move[1:],axis=1).max()
    return np.clip([1.,(length-.06)/.04,along/.05,across/.014,turn/.4,offset/.02,drift/.015],-2.,2.)


def label(command,forecast,observed):
    """Only a fresh camera estimate may supply the learning target."""
    basis,_ = frame(np.asarray(command,float))
    xy = basis@(observed[0,:2]-forecast[0,:2])
    return np.r_[xy,wrap(yaw(observed[0])-yaw(forecast[0]))]


class Residual:
    def __init__(self):
        self.precision = RIDGE*np.eye(WIDTH)
        self.rhs = np.zeros((WIDTH,3))
        self.count = 0
        self.frozen = False

    def weights(self):
        return np.linalg.solve(self.precision,self.rhs)

    def novelty(self,x):
        return float(np.log1p(x@np.linalg.solve(self.precision,x)))

    def predict(self,x,command,forecast):
        basis,_ = frame(np.asarray(command,float))
        with_update = np.asarray(forecast,float).copy()
        delta = (x@self.weights()).clip(-CAP,CAP)
        change = np.r_[basis.T@delta[:2],delta[2]]
        with_update[0] = apply(with_update[0],change)
        return with_update

    def update(self,x,y):
        if self.frozen:
            raise RuntimeError('Test-time learning is disabled')
        if (x.shape != (WIDTH,) or y.shape != (3,) or not np.isfinite(x).all()
                or not np.isfinite(y).all()):
            raise ValueError('Invalid visual experience')
        self.precision += np.outer(x,x)
        self.rhs += np.outer(x,y.clip(-2.*CAP,2.*CAP))
        self.count += 1

    def freeze(self):
        self.frozen = True
        self.precision.flags.writeable = self.rhs.flags.writeable = False

    def snapshot(self):
        return dict(weights=self.weights(), precision=self.precision.copy(), rhs=self.rhs.copy(),
                    count=np.array(self.count))
