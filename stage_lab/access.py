"""Reconstruct each of the 35 relative contact tests for pushes three and four."""
from argparse import ArgumentParser
from functools import lru_cache
import json

import numpy as np

from reach_lab import contact
from unified_lab.arm_score import _scan
from .robot import ROOT
from .score_protocol import verify_cases


@lru_cache(None)
def geometry(folder):
    digest = json.loads((folder/'manifest.json').read_text())['scan_sha256']
    return _scan(folder/'scan.npz',digest)[2]


def mask(state,goal,layout):
    delta = goal-state[0,:2]
    heading = np.arctan2(delta[1],delta[0])
    turn = np.deg2rad(np.repeat([-28,-16,-7,0,7,16,28],5))
    travel = np.linalg.norm(delta)*np.cos(turn)+.004
    offset = np.tile([-.026,-.012,0,.012,.026],7)
    _,ok = contact.rays(contact.frame(state,layout),state[0,:2],heading+turn,offset,travel)
    return ''.join('1' if flag else '0' for flag in ok)


def reconstruct(folder,index):
    stem = folder/f'full-{index:03d}'
    plans = json.loads(stem.with_suffix('.json').read_text())['plans']
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        goal,observed = z['goal'],z['observed']
    layout = geometry(folder)
    rows = {}
    for push,p in enumerate(plans,1):
        h = p.get('horizon',{})
        if not h.get('backward'):
            continue
        if push not in (3,4):
            raise ValueError('Unexpected backward search')
        options = []
        for j,f in enumerate(h['finalists']):
            if not f['feasible']:
                continue
            m = mask(np.asarray(f['path'][0]),goal,layout)
            if m.count('1') != f['lanes'] or len(m)!=35:
                raise ValueError('Lane mask disagrees with planning log')
            actual = None
            if j==h['selected'] and push<len(observed) and np.isfinite(observed[push]).all():
                actual = mask(observed[push],goal,layout)
            options.append(dict(predicted=m,actual=actual,chosen=j==h['selected']))
        rows[str(push)] = dict(tier=h['budget_level'],via=h['staging_rays'],
                               moves=h['move_rays'],masks=options)
    return rows


def compare(pairs):
    # Both angles and offsets are relative to the local goal line at each pose.
    joint = sum(a==b=='1' for x,y in pairs for a,b in zip(x,y,strict=True))
    predicted = sum(x.count('1') for x,_ in pairs)
    observed = sum(y.count('1') for _,y in pairs)
    union = predicted+observed-joint
    return dict(observations=len(pairs),slots=35*len(pairs),open_in_both=joint,
                predicted_only=predicted-joint,observed_only=observed-joint,
                closed_in_both=35*len(pairs)-union,pooled_iou=joint/union if union else None,
                completely_blocked=sum('1' in x and '1' not in y for x,y in pairs))


def audit():
    study = json.loads((ROOT/'scores/paired.json').read_text())
    verify_cases(study,'paired')
    pairs = {'3':[],'4':[]}
    for row in study['cases']:
        data = reconstruct(ROOT/'paired'/row['split'],row['case'])
        for search in row['full']['searches']:
            if not search['backward']:
                continue
            k = str(search['stroke']+1)
            chosen = [f for f in data[k]['masks'] if f['chosen']]
            if len(chosen)!=bool(search['queue_length']):
                raise ValueError('Missing or duplicated selected approach')
            if not chosen:
                continue
            x,y = chosen[0]['predicted'],chosen[0]['actual']
            if (x.count('1'),y and y.count('1'))!=(search['selected_lanes'],search['observed_lanes']):
                raise ValueError('Inconsistent approach counts')
            if y is not None:
                pairs[k].append((x,y))
    result = {k:compare(v) for k,v in pairs.items()}
    result['all'] = compare(pairs['3']+pairs['4'])
    if result['all']['observations']!=study['full']['staging']['overall']['measured']:
        raise ValueError('Missing paired observations')
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    path = ROOT/'access.json'
    stats = audit()
    if parser.parse_args().publish:
        path.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    elif json.loads(path.read_text())!=stats:
        raise ValueError('Reconstructed geometry differs from saved results')
    print(stats)
