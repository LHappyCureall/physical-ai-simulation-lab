"""Distribute physical lanes through a shared queue while keeping the original solver."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def load():
    src = Path(__file__).with_suffix('.cpp')
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('V120 needs the same g++ toolchain as the contact solver')
    flags = ['-std=c++17','-O3','-shared','-static' if os.name=='nt' else '-fPIC']
    key = hashlib.sha256(src.read_bytes()+repr((flags,compiler,platform.machine())).encode()).hexdigest()[:20]
    folder = src.parents[1]/'runs/native'
    folder.mkdir(parents=True,exist_ok=True)
    dst = folder/('dispatch-'+key+('.dll' if os.name=='nt' else '.so'))
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=folder) as d:
            path = Path(d)/dst.name
            subprocess.run([compiler,*flags,str(src),'-o',str(path)],check=True)
            try:
                os.replace(path,dst)
            except PermissionError:
                if not dst.is_file():
                    raise
    fn = ct.CDLL(str(dst)).drain
    fn.restype = None
    fn.argtypes = [ct.c_void_p]*2+[ct.c_int]*4+[ct.c_void_p,ct.c_int]+[ct.c_void_p]*9
    return fn


def launch(engine,state,props,cells,sizes,curves,output,counters,reset,peaks,adaptive=1):
    """Flatten [queue, material] only. Every temporal trajectory stays sequential."""
    n = len(curves)
    lanes = props.size//6
    depth = curves.size//(183*n)
    stride = 0 if state.ndim==2 else 36
    arrays = (state,props,cells,sizes,curves,engine.weights,output,counters,reset,peaks)
    counts = ((n if stride else 1)*36,6*lanes,42,3,183*depth*n,engine.weights.size,
              n*lanes*depth*36,n*lanes*8,6,n*lanes*depth)
    if (engine.weights.size!=3519 or not 1<=depth<=4 or lanes<1 or not 0<n*lanes<100000 or
            any(a.size!=count or not a.flags.c_contiguous or
                a.dtype!=(np.int32 if j==3 else np.float64)
                for j,(a,count) in enumerate(zip(arrays,counts,strict=True)))
            or any(not a.flags.writeable for a in (output,counters,peaks))):
        raise ValueError('Invalid parallel solver buffer')
    block = [a.ctypes.data for a in arrays]
    next_index = ct.c_int(0)
    fn = load()
    args = (ct.cast(engine.worker.peak,ct.c_void_p),ct.byref(next_index),n,lanes,depth,
            int(adaptive),block[0],stride,*block[1:])
    def drain(_):
        fn(*args)
    list(engine.pool.map(drain,range(min(getattr(engine,'workers',6),n*lanes))))
