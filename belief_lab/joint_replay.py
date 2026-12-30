"""Verify V151 interventions on the recorded V148 servo states and previous requests."""
from collections import Counter

import numpy as np

from repeat_lab import planner,lateral_data
from . import joint


def replay():
    counts = Counter()
    for family in ('low','high','west','east'):
        folder = lateral_data.ARCHIVE/'repeat/paired'/family
        for case in range(27):
            src = folder/f'full-{case:03d}'
            log = lateral_data.read(src.with_suffix('.json'))
            with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
                obs,cmds,requests,poses,goal = (z[k] for k in ('observed','actions','servo_delta','servo_pose','goal'))
            first = 0
            for k,cmd in enumerate(cmds[1:],1):
                p = log['plans'][k]
                controller = joint.Controller(planner.select_servo('full',k,p),p)
                previous = np.zeros(2)
                axes = np.stack(joint.lateral.prior.basis(cmd))
                counts['strokes'] += 1
                for e in log['events'][k]:
                    request = controller.feedback(poses[first],obs[k],obs[0],goal,cmd,
                                                  np.array(p['predicted'][0]),e['tick'],previous)
                    row = controller.events[-1]
                    # Freeze today's input and the archived previous offset. A hypothetical
                    # V151 change is never carried into the next recorded observation.
                    change = 1000.*axes@(request-requests[first])
                    np.testing.assert_allclose(change,[row['joint_forward_mm'],row['joint_left_mm']],
                                               atol=1.e-6,rtol=0.)
                    if (np.linalg.norm(request)>.01000001 or
                            (e['alarm'] or e['latched']) and row['joint_active']):
                        raise ValueError('Unexpected guard override')
                    counts['samples'] += 1
                    counts['changed_samples'] += row['joint_active']
                    counts['forward'] += int(row['joint_forward_mm']>0.)
                    counts['lateral'] += int(row['joint_left_mm']!=0.)
                    counts['both'] += int(row['joint_left_mm']!=0. and row['joint_forward_mm']>0.)
                    previous = requests[first]
                    first += 1
                counts['changed_strokes'] += any(e['joint_active'] for e in controller.events)
            if first!=len(poses) or first!=len(requests):
                raise ValueError('Incomplete observations')
    return dict(counts)


if __name__=='__main__':
    print(replay())
