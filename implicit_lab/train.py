"""Train contact compliance and friction through the implicit stationarity adjoint."""
from pathlib import Path
import argparse
from recursive_lab.train import train
from .engine import Engine


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument('--seed',type=int,choices=(25026,25027,25028),default=25026)
    args = p.parse_args()
    train(args.src,args.out,args.device,args.steps,engine_type=Engine,
          prefix='i25',seed=args.seed,long_n=48,rand_n=80)
