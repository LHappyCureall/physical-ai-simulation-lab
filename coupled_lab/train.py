"""Matched 72 s training with optional emphasis on rotation and spin."""
import argparse
from pathlib import Path
from recursive_lab.train import train
from .engine import Engine


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('src',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--control',action='store_true')
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--steps',type=int,default=2880)
    args = cli.parse_args()
    train(args.src,args.out,args.device,args.steps,engine_type=Engine,
          prefix='i27',seed=27028,long_n=48,rand_n=80,
          rotation_weight=1. if args.control else 2.,spin_weight=.004 if args.control else .012)
