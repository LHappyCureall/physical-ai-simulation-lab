"""Select a V80 gain or loss and verify travel and clearance on the original commands."""
import sys

import numpy as np

from budget_render import main, select as select_pair
from clearance_render import first_contact
from continual_render import MODES, digest
from drive_lab import backward, robot, score
from pose_lab.audit import read
from reach_lab import contact
from stage_render import compare_openings, contacts, evidence
from unified_lab.arm_score import _scan


RULE = ('Prefer both using all five pushes with a changed V80 fourth or fifth command '
        'after removing only the travel or guard cost. Next take any five-push pair, then '
        'a V80 fourth push with such a change, a V80 fourth push, or any discordant pair. '
        'Within each priority sort by case number, then low, high, west and east.')


def without(h, term):
    """Intervene on one fee, retaining the same feasible queues and their poses."""
    pool = h['finalists']
    valid = [j for j,f in enumerate(pool) if f['feasible']]
    other = min(valid, key=lambda j: pool[j]['cost_m']-pool[j][term])
    return dict(index=other, body=pool[other]['body'],
                command_change=pool[other]['commands'][0]!=pool[h['selected']]['commands'][0])


def priority(root, direction, rows, report):
    full = rows['full']
    n = len(full['actions'])
    if n < 4:
        return 4
    both = all(len(r['actions'])==5 for r in rows.values())
    changed = any(without(p['horizon'],term)['command_change']
                  for p in full['log']['plans'][3:n] for term in score.NEW_COSTS)
    return (0 if both else 2) + int(not changed)


def audit_reach(root, meta, full):
    folder = root/'paired'/meta['split']
    geometry = _scan(folder/'scan.npz', meta['scan_sha256'])[2]
    with np.load(folder/f"full-{meta['case']:03d}.npz",allow_pickle=False) as z:
        observed = z['observed']
    cache = dict(drive=backward.load())
    manifest = read(folder/'manifest.json')
    for key,path in [('drive_sha256',robot.DRIVE),('world_sha256',robot.WORLD)]:
        meta[key] = digest(path)
        if manifest[key] != meta[key]:
            raise ValueError('Unexpected paired model weights')
    for stage in meta['full']['stages'][1:]:
        k = stage['push']
        p = full['log']['plans'][k-1]
        h = p['horizon']
        f = h['finalists'][h['selected']]
        check = dict(stroke=k-1, queue_length=stage['planned_strokes'])
        score.drive_matches(check,h,observed,full['goal'],geometry,p,cache)
        gap = score.clearance(contact.frame(observed[k-1],geometry),f['commands'][0])
        np.testing.assert_allclose(gap,f['clearance_mm'],rtol=0.,atol=1.e-6)
        stage.update(drive_rays=h['drive_rays'], unsafe_removed=h['unsafe_removed'],
                     clearance_mm=f['clearance_mm'], capacity_mm=f['capacity_mm'],
                     residual_mm=f['residual_mm'], drive_selected=check['drive_selected'],
                     observed_residual_mm=check.get('observed_residual_mm'),
                     drive_cost_mm=1000*f['drive_cost_m'], guard_cost_mm=1000*f['guard_cost_m'],
                     without_drive=without(h,'drive_cost_m'), without_guard=without(h,'guard_cost_m'))


def select(root, direction, split=None, case=None):
    winner = 'V80' if direction == 'gain' else 'V46'
    terms = ('reach_cost_m', 'fork_cost_m', 'world_cost_m', 'stage_cost_m', 'drive_cost_m', 'guard_cost_m')
    rows, meta = select_pair(root, direction, split, case, bench=robot, priority=priority,
                             rule=winner+' alone passes. '+RULE, extra_terms=terms)
    meta['version'] = 'V80'
    for m in MODES:
        score.project(rows[m]['log']['plans'], m)
        meta[m]['probe'] = first_contact(root, meta, m, rows[m])
        for stage, details in zip(meta[m]['stages'], contacts(root, meta, m, rows[m])):
            np.testing.assert_allclose(sum(details['hand_Ns_by_body']), stage['hand_impulse_Ns'],
                                       rtol=0., atol=1.e-8)
            stage.update(details)
    full = rows['full']
    plans = full['log']['plans']
    c = meta['clearance'] = plans[0]['clearance']
    action = full['actions'][0].tolist()
    if (not c['accepted'] or c['modified'] != (c['original'] != action)
            or not c['after_mm'] >= c['margin_mm'] or c['margin_mm'] != 8.):
        raise ValueError('Unverified opening policy')
    if c['modified']:
        meta['changes'].insert(0, dict(push=1, tick=0, original=c['original'], executed=action,
                                       original_body=0, executed_body=0))
    for stage in meta['full']['stages'][1:]:
        k = stage['push']
        stage.update(evidence(plans[k-1], full['goal'], k))
        if k == 5 and len(plans[3]['commands']) == 2:
            previous = np.asarray(plans[3]['commands'][1][:4]).reshape(2, 2)
            actual = full['actions'][4, :4].reshape(2, 2)
            stage['replan_xy_shift_mm'] = (1000*np.linalg.norm(actual-previous, axis=1)).tolist()
    compare_openings(root, meta, full)
    audit_reach(root, meta, full)
    return rows, meta


if __name__ == '__main__':
    sys.exit(main(selector=select, bench=robot, description=__doc__))
