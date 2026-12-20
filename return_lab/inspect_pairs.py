"""V48 offline comparison, aligned by observed stroke count."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from passage_lab.inspect_pairs import export, page
from .robot import protocol


def annotate(action, trace, goal):
    if not trace:
        return {}
    best = min(1000*np.linalg.norm(np.asarray(q['path'])[-1, 0, :2]-goal)
               for q in trace['finalists'] if q['feasible'])
    line = f"Estimated friction {action['estimated_friction']:.2f} · Best queue miss {best:.2f} mm"
    if 'adapt' in trace:
        leader = trace['finalists'][trace['selected']]
        line += f" · Adaptation {trace['adapt']:.0%} · Backward cost {leader['backward_mm']:.2f} mm"
    return dict(detail=line)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    payload = export(args.root, schedule=protocol, detail=annotate)
    payload.update(versions=['V46','V48'], label=' · Backward planning')
    body = page(payload)
    (args.root/'inspect.html').write_text(body, encoding='utf8', newline='\n')
    print('Wrote', len(payload['rows']), 'pairs')
