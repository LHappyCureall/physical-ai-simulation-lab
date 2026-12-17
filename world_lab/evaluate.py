"""Freeze validation-selected weights and score free rollouts on unseen worlds."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .model import rollout
from .train import dataset
from .unroll import load_net


def evaluate(data, checkpoint, output, check=False):
    torch.set_num_threads(1)
    if not check:
        output.mkdir(exist_ok=False,parents=True)
    digest = hashlib.sha256((data/"manifest.json").read_bytes()).hexdigest()
    config = json.loads((checkpoint/"unroll.json").read_text())["config"]
    if digest != config["manifest"]:
        raise ValueError("Source manifest changed since training")
    net = load_net(checkpoint/"best.npz").eval()
    for n in (4,6,8):
        state,attrs,action = dataset(data,"test",n)
        record = dict(state=state.numpy(), attrs=attrs.numpy(), action=action.numpy())
        for name,model in (("predicted",net),("baseline",None)):
            record[name] = rollout(model,state[:,0],attrs,action).numpy()
        file=output/f"replay_{n}.npz"
        if check:
            with np.load(file,allow_pickle=False) as saved:
                for name,array in record.items():
                    np.testing.assert_allclose(array,saved[name],atol=1e-5,rtol=1e-5)
        else:
            np.savez_compressed(file,**record)
        print(f"{n} objects | {len(state)} worlds | {action.size(1)} predicted steps",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check",action="store_true",help="Compare with recorded predictions")
    args=parser.parse_args()
    evaluate(args.data,args.checkpoint,args.output,args.check)
