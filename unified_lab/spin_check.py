"""Score the frozen angular propagation follow-up on a fresh spincheck recording."""
import argparse
import json
from pathlib import Path
from .score import motion
from .model import load


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    model = load(args.root/'model/weights.npz')
    result,_ = motion(args.data,'spincheck',model)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
