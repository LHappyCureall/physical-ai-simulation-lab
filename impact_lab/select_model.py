"""Select a contact checkpoint by full open-loop validation error."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from .rollout import read, weights, rollout, error


def select(src, val, out):
    out.mkdir(parents=True, exist_ok=False)
    s, a, f = read(val)
    fit = json.loads((src/'fit.json').read_text())
    for item in fit['history']:
        step = item['step']
        pred = rollout(s[:, 0], a, f, weights(src/f'contact_{step}.npz'))
        item['validation_path_mm'] = float(error(s, pred).mean())
        print(step, round(item['validation_path_mm'], 4))
    best = min(fit['history'], key=lambda x: x['validation_path_mm'])
    fit['selected'] = best['step']
    print('selected', fit['selected'])
    shutil.copyfile(src/f"contact_{best['step']}.npz", out/'contact.npz')
    (out/'contact.json').write_text(json.dumps(fit, indent=2, allow_nan=False)+'\n',
                                    encoding='utf8', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'val', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    select(args.fit, args.val, args.out)
