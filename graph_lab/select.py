"""Select by complete 12-second validation rollouts. Reuse the frozen V13 edge law."""
import argparse
import json
from pathlib import Path
import shutil
from impact_lab.rollout import error, weights, rollout
from .data import checked, write_json
from .solver import solver


def select(source, fit, base, out):
    out.mkdir(parents=True, exist_ok=False)
    state, attrs, actions = checked(source, 'val')
    contact = weights(base)
    meta = json.loads((fit/'train.json').read_text())
    def evaluate(method):
        p = rollout(state[:, 0], attrs, actions, contact, coupled=method)
        d = error(state, p)
        return dict(path_mm=float(d.mean()), first_second_mm=float(d[:, :120].mean()),
                    final_mm=float(d[:, -1].mean()))
    meta['independent'] = evaluate(None)
    meta['joint'] = evaluate(solver())
    for item in meta['history']:
        step = item['step']
        item.update(evaluate(solver(weights(fit/f'graph_{step}.npz'))))
        print(step, round(item['path_mm'], 3), round(item['first_second_mm'], 4), flush=True)
    best = min(meta['history'], key=lambda x: x['path_mm'])
    meta['selected'] = best['step']
    shutil.copyfile(fit/f"graph_{best['step']}.npz", out/'graph.npz')
    write_json(out/'train.json', meta)
    print('selected', meta['selected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'fit', 'base', 'out'):
        parser.add_argument(key, type=Path)
    arg = parser.parse_args()
    select(arg.source, arg.fit, arg.base, arg.out)
