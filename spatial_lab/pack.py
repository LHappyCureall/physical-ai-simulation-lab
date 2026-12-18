"""Build 100 ms training targets with an additional state 25 ms before each endpoint."""
from pathlib import Path
import argparse
import numpy as np
from object_lab.model import pack, encode


def prepare(src,key,out):
    out.mkdir(exist_ok=True,parents=True)
    if not key.startswith('arm'):
        np.savez_compressed(out/f'{key}.npz',**pack(src,key))
    with np.load(src/f'{key}.npz') as z:
        s = z['state']
        if key.startswith('arm'):
            s[...,:2] -= s[:,:1,:1,:2].copy()
        probe = encode(s[:,9::12])
        assert probe.shape[1]==(s.shape[1]-1)//12
        np.savez_compressed(out/f'{key}_prior.npz',state=probe)
        print(key,probe.shape,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('keys',nargs='+')
    args = parser.parse_args()
    for key in args.keys:
        prepare(args.src,key,args.dest)
