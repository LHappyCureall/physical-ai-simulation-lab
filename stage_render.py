"""Select V76 gains or losses that show how Franka leaves room for the next contact."""
import sys

import numpy as np

from budget_render import main, select as select_pair
from clearance_render import first_contact
from continual_render import MODES
from cycle_render import evidence as forecast
from pose_lab.audit import read
from stage_lab import backward, robot
from stage_lab.score import access, project
from unified_lab.arm_score import _scan


RULE = ('Prefer a measured neighbor move on push 3 or 4 with both controllers using push 5, '
        'then a measured move on 3 or 4, then any measured move before push 5. Require a '
        'neighbor command, over 1e-7 N s of direct paddle impulse on that body and at least '
        '1 mm of settled XY motion. Otherwise prefer both reaching push 5, then V76 using '
        'push 4, then any discordant outcome. Within each group prefer a V76 command change '
        'on removal of the staging cost, then order by case number and low, high, west, east.')


def contacts(root, report, mode, row):
    """Measure the direct impulse and resulting center motion separately for each body."""
    src = root/'paired'/report['split']/f"{mode}-{report['case']:03d}.npz"
    with np.load(src, allow_pickle=False) as z:
        hand = z['paddle'].astype(float)
    if hand.shape != (row['end'], 3) or not np.isfinite(hand).all() or (hand < 0).any():
        raise ValueError('Invalid contact trace')
    result = []
    for i, (a, b) in enumerate(zip(row['ticks'], row['ticks'][1:])):
        body = row['log']['plans'][i].get('horizon', {}).get('body', 0)
        start, end = row['state'][[a, b], :, :2].astype(float)
        impulse = hand[a:b].sum(axis=0)
        delta = 1000*np.linalg.norm(end-start, axis=1)
        moved = body in (1, 2) and impulse[body] > 1.e-7 and delta[body] >= 1.
        phases = row['phase'][a:b]
        descent = phases == 1
        early = np.flatnonzero(descent & (hand[a:b] > 1.e-7).any(axis=1))
        sweep = np.flatnonzero(phases == 2)
        if not descent.any() or not len(sweep):
            raise ValueError('Missing descent or sweep phase')
        result.append(dict(hand_Ns_by_body=impulse.tolist(), settled_motion_mm=delta.tolist(),
                           descent_Ns_by_body=hand[a:b][descent].sum(axis=0).tolist(),
                           first_descent_contact_tick=int(a+early[0]) if len(early) else None,
                           sweep_tick=int(a+sweep[0]),
                           moved_neighbor=bool(moved)))
    return result


def without_stage(h):
    """Rerank the fixed feasible finalists, removing only their staging charge."""
    pool = h['finalists']
    valid = [j for j, f in enumerate(pool) if f['feasible']]
    other = min(valid, key=lambda j: pool[j]['cost_m'] - pool[j]['stage_cost_m'])
    return other, pool[other]['commands'][0] != pool[h['selected']]['commands'][0]


def priority(root, direction, rows, report):
    moves = {i for m in MODES for i, e in enumerate(contacts(root, report, m, rows[m])[:4], 1)
             if e['moved_neighbor']}
    five = all(len(r['actions']) == 5 for r in rows.values())
    count = len(rows['full']['actions'])
    if moves & {3, 4}:
        group = 0 if five else 1
    elif moves:
        group = 2
    elif five:
        group = 3
    else:
        group = 4 if count >= 4 else 5
    changed = any(without_stage(p['horizon'])[1] for p in rows['full']['log']['plans'][2:min(count,4)])
    return 2*group + int(not changed)


def evidence(plan, goal, k):
    """Keep opening counts and staging costs separate from actual contact on the next push."""
    h = plan['horizon']
    selected = h['finalists'][h['selected']]
    other, changed = without_stage(h)
    flags = {key: h[key] for key in ('budget_level', 'backward', 'staging_rays', 'move_rays')}
    return dict(**forecast(plan, goal, k), **flags, lanes=selected['lanes'] if h['backward'] else None,
                stage_cost_mm=1000*selected['stage_cost_m'], without_stage_cost=other,
                without_stage_body=h['finalists'][other]['body'],
                stage_changes_command=changed)


def compare_openings(root, meta, full):
    """Repeat the geometric check from settled RGB-D observations on each side of a push."""
    folder = root/'paired'/meta['split']
    meta['scan_sha256'] = read(folder/'manifest.json')['scan_sha256']
    layout = _scan(folder/'scan.npz', meta['scan_sha256'])[2]
    with np.load(folder/f"full-{meta['case']:03d}.npz", allow_pickle=False) as z:
        observed = z['observed']
    if len(observed) != len(full['ticks']):
        raise ValueError('RGB-D observations are not aligned to the decision clock')
    goal = full['goal']
    for stage in meta['full']['stages'][1:]:
        if not stage['backward']:
            continue
        k = stage['push']
        h = full['log']['plans'][k-1]['horizon']
        audit = dict(stroke=k-1, queue_length=stage['planned_strokes'])
        access(audit, h, observed, goal, layout)
        stage.update(lanes_before_rgbd=backward.lanes(observed[k-1], goal, layout),
                     lanes_after_rgbd=audit['observed_lanes'],
                     move_selected=audit['move_selected'], staging_selected=audit['staging_selected'])


def select(root, direction, split=None, case=None):
    winner = 'V76' if direction == 'gain' else 'V46'
    terms = ('reach_cost_m', 'fork_cost_m', 'world_cost_m', 'stage_cost_m')
    rows, meta = select_pair(root, direction, split, case, bench=robot, priority=priority,
                             rule=winner+' alone passes. '+RULE, extra_terms=terms)
    meta['version'] = 'V76'
    for m in MODES:
        project(rows[m]['log']['plans'], m)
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
    return rows, meta


if __name__ == '__main__':
    sys.exit(main(selector=select, bench=robot, description=__doc__))
