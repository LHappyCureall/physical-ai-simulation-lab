"""Parallel inference for V33 compound contacts. Each task owns a queue of strokes."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.protocol import path


STATS = ('ticks', 'newton', 'pcg', 'blocks', 'diagonal', 'fallback', 'unconverged', 'peak_residual')


def _load():
    src = Path(__file__).with_name('contact.cpp').resolve()
    flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-fno-math-errno', '-shared']
    flags += ['-static'] if os.name == 'nt' else ['-fPIC']
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('Install g++ (C++17) on PATH to build the V34 verifier')
    tag = str((platform.system(), platform.machine(), compiler, flags))
    key = hashlib.sha256(src.read_bytes()+tag.encode()).hexdigest()[:20]
    folder = src.parents[1]/'runs'/'native'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/('contacts-'+key+('.dll' if os.name == 'nt' else '.so'))
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            built = Path(tmp)/target.name
            subprocess.run([compiler, *flags, str(src), '-o', str(built)], check=True)
            try:
                os.replace(built, target)
            except PermissionError:
                if not target.is_file():
                    raise
    dll = ct.CDLL(str(target))
    fn = dll.verify
    fn.restype = None
    fn.argtypes = [ct.c_int]*3+[ct.c_void_p]*8
    fn.peak = dll.verify_peak
    fn.peak.restype = None
    fn.peak.argtypes = fn.argtypes+[ct.c_void_p]*2
    return fn


def _weights(file):
    data = []
    with np.load(file, allow_pickle=False) as w:
        for name, dims in [('contact', (16, 48, 32, 4)), ('spin', (22, 24, 16, 3))]:
            for i, (a, b) in enumerate(zip(dims, dims[1:])):
                for suffix, shape in [('weight', (b, a)), ('bias', (b,))]:
                    x = w[f'{name}.{2*i}.{suffix}']
                    if x.shape != shape or not np.isfinite(x).all():
                        raise ValueError('Invalid V33 weights')
                    data.append(x.ravel())
    return np.concatenate(data).astype(np.float64)


class Verifier:
    def __init__(self, weights_path, workers=6):
        self.weights = _weights(weights_path)
        self.worker = _load()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='contact')

    def close(self):
        self.pool.shutdown()

    def predict(self, s, queues, layout, points, adaptive=True, *, reset_xy=None):
        s, queues, points = (np.asarray(x, dtype=np.float64) for x in (s, queues, points))
        if (s.shape != (3, 7) or len(layout) != 3 or queues.ndim != 3 or queues.shape[2] != 5
                or queues.shape[1] not in ((1, 2) if reset_xy is None else (1, 2, 3, 4))
                or not len(queues) or (queues[..., 4] <= 0).any()
                or points.ndim != 3 or points.shape[1:] != (3, 8) or not len(points)):
            raise ValueError('Invalid poses, stroke horizon or material points')
        cells = np.zeros((3, 7, 2))
        sizes = np.array(list(map(len, layout)), np.int32)
        for i, part in enumerate(layout):
            if not 1 <= sizes[i] <= 7 or np.shape(part) != (sizes[i], 2):
                raise ValueError('Invalid compound layout')
            cells[i, :sizes[i]] = part
        if not all(np.isfinite(x).all() for x in (s, queues, points, cells)):
            raise ValueError('Nonfinite request')
        axes = Rotation.from_quat(s[:, 3:]).as_matrix().transpose(0, 2, 1)
        state = np.ascontiguousarray(np.column_stack((s[:, :3], axes.reshape(3, 9))))
        props = np.ascontiguousarray(points[..., :2].clip(-1., 1.))
        curves = np.ascontiguousarray(path(queues[:, :, None], np.arange(61)/60.))
        n, h = queues.shape[:2]
        out = np.empty((n, len(points), h, 3, 12))
        stats = np.zeros((n, len(STATS)))
        if reset_xy is not None:
            reset_xy = np.ascontiguousarray(reset_xy, dtype=np.float64)
            if reset_xy.shape != (3, 2) or not np.isfinite(reset_xy).all():
                raise ValueError('Expected three reset centers')
            peaks = np.empty((n, len(points), h))

        def task(i):
            arrays = (state, props, cells, sizes, curves[i], self.weights, out[i], stats[i])
            fn = self.worker
            if reset_xy is not None:
                fn = fn.peak
                arrays += (reset_xy, peaks[i])
            fn(len(points), h, int(adaptive), *(a.ctypes.data for a in arrays))

        if reset_xy is not None and getattr(self,'dispatch',None) is not None:
            stats = np.zeros((n*len(points), len(STATS)))
            self.dispatch(self,state,props,cells,sizes,curves,out,stats,reset_xy,peaks,adaptive)
        elif reset_xy is not None and n < 6 and len(points) > 1:
            # A deep beam can have just one finalist. Split the material
            # lanes across the same worker pool, with private counters.
            stats = np.zeros((n*len(points), len(STATS)))

            def scenario(k):
                i, j = divmod(k, len(points))
                arrays = (state, props[j], cells, sizes, curves[i], self.weights,
                          out[i, j], stats[k], reset_xy, peaks[i, j:])
                self.worker.peak(1, h, int(adaptive), *(a.ctypes.data for a in arrays))

            list(self.pool.map(scenario, range(len(stats))))
        else:
            list(self.pool.map(task, range(n)))
        if not np.isfinite(out).all() or not np.isfinite(stats).all():
            raise RuntimeError('Diverged in native verifier')
        result = np.empty((*out.shape[:-1], 7))
        result[..., :3] = out[..., :3]
        R = out[..., 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        result[..., 3:] = Rotation.from_matrix(R).as_quat().reshape(*out.shape[:-1], 4)
        totals = dict(zip(STATS[:-1], map(int, stats.sum(0)[:-1])))
        answer = result, dict(totals, peak_residual=float(stats[:, -1].max()))
        if reset_xy is None:
            return answer
        if not np.isfinite(peaks).all():
            raise RuntimeError('Nonfinite displacement trace')
        return (*answer, peaks)
