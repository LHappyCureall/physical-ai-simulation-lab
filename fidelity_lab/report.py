"""Score a new experiment without modifying a frozen reference run."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from object_lab.score import save
from .audit import CHECKS, measure, sources


def publish(root, gpu=False):
    torch.set_num_threads(1)
    if (root/'sources.json').exists():
        raise FileExistsError('This run already has a manifest. Use fidelity_lab.audit for replay.')
    before = sources(root)
    for key in CHECKS[2:]:
        save(root/f'scores/{key}.json', measure(root, key, gpu))
        print('Scored', key, flush=True)
    if sources(root) != before:
        raise RuntimeError('Inputs changed while scoring')
    save(root/'sources.json', before)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--gpu', action='store_true', help='Also regenerate all CUDA decisions')
    args = parser.parse_args()
    publish(args.root, args.gpu)
