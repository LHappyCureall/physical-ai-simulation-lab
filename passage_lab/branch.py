"""Extend a tree by one physical stroke, preserving the native 3×12 state.

The native solver parks every body at rest between strokes. Copying its raw
orientation axes directly avoids a quaternion reconstruction between siblings.
The five material verification lanes still rerun every shortlisted sequence.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from fidelity_lab.native import STATS
from pose_lab.protocol import path
from reach_lab.planner import _sum


@dataclass
class Layer:
    commands: np.ndarray
    bodies: np.ndarray
    axes: np.ndarray
    raw: np.ndarray
    peaks: np.ndarray


class Branch:
    def __init__(self, engine, state, origin, layout, nominal, stats):
        self.engine, self.stats = engine, stats
        self.props = np.ascontiguousarray(nominal[:, :2].clip(-1., 1.), dtype=np.float64)
        self.cells = np.zeros((3, 7, 2))
        self.sizes = np.array([len(c) for c in layout], np.int32)
        self.reset = np.ascontiguousarray(origin[:, :2], dtype=np.float64)
        axes = Rotation.from_quat(state[:, 3:]).as_matrix().transpose(0, 2, 1)
        self.initial = np.ascontiguousarray(np.column_stack((state[:, :3], axes.reshape(3, 9))),
                                             dtype=np.float64)
        if (np.shape(layout[0])[1:] != (2,) or self.sizes.shape != (3,)
                or np.any((self.sizes < 1) | (self.sizes > 7))
                or self.props.shape != (3, 2) or self.reset.shape != (3, 2)
                or self.initial.shape != (3, 12)):
            raise ValueError('Malformed geometry or pose')
        for i, c in enumerate(layout):
            self.cells[i, :len(c)] = c
        if any(not np.isfinite(a).all() for a in (self.props, self.cells, self.reset, self.initial)):
            raise ValueError('Non-finite launch data')

    def extend(self, actions, ids, parent=None):
        """ids are focus body indices for roots and parent indices thereafter."""
        u = np.ascontiguousarray(actions, dtype=np.float64)
        n = len(u)
        ix = np.asarray(ids, dtype=np.int64)
        limit = 3 if parent is None else len(parent.commands)
        if (not n or u.shape != (n, 5) or ix.shape != (n,) or np.any((ix < 0) | (ix >= limit))
                or not np.isfinite(u).all() or (u[:, 4] <= 0.).any()):
            raise ValueError('Invalid expansion')
        curves = np.ascontiguousarray(path(u[:, None], np.arange(61)/60.))
        out = np.empty((n, 3, 12))
        stats = np.zeros((n, len(STATS)))
        peaks = np.empty((n, 1))
        def evaluate(i):
            current = self.initial if parent is None else parent.axes[ix[i]]
            args = (current, self.props, self.cells, self.sizes, curves[i], self.engine.weights,
                    out[i], stats[i], self.reset, peaks[i])
            self.engine.worker.peak(1, 1, 1, *(a.ctypes.data for a in args))
        if getattr(self.engine,'dispatch',None) is not None:
            initial = self.initial if parent is None else parent.axes[ix]
            self.engine.dispatch(self.engine,initial,self.props,self.cells,self.sizes,curves,
                                 out,stats,self.reset,peaks)
        else:
            list(self.engine.pool.map(evaluate, range(n)))
        if not all(np.isfinite(x).all() for x in (out, stats, peaks)):
            raise ValueError('Invalid physical branch')
        counts = dict(zip(STATS[:-1], map(int, stats.sum(0)[:-1])))
        _sum(self.stats, dict(counts, peak_residual=float(stats[:, -1].max())))
        matrix = out[..., 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        quat = Rotation.from_matrix(matrix).as_quat().reshape(n, 3, 4)
        raw = np.concatenate((out[..., :3], quat), axis=-1)[:, None, None]
        commands = u[:, None]
        peaks = peaks[:, None]
        if parent is None:
            return Layer(commands, ix, out, raw, peaks)
        return Layer(np.concatenate((parent.commands[ix], commands), axis=1), parent.bodies[ix],
                     out, np.concatenate((parent.raw[ix], raw), axis=2),
                     np.concatenate((parent.peaks[ix], peaks), axis=2))
