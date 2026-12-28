"""Trace counterfactual support to reopened searches, and rewards to executed strokes."""
import numpy as np

from anchor_lab import learn_data as historical,robot as v108
from anchor_lab.learn_data import (SPLITS,REFERENCE,branches,load,observation,sample,v104)
from object_lab.observations import digest
from pose_lab.audit import read
from . import learn


def partition(layout):
    # V108 has become training data. Keep the older retention/test partitions intact.
    if layout[0] in ('anchor','ablate108'):
        return 'fit'
    return historical.partition(layout[2])


def label(v,h,shadow=None):
    admitted = any(f['feasible'] and f['generated'] for f in h['finalists'])
    if shadow is None:
        if v.get('fallback',False):
            raise ValueError('No counterfactual label for a withheld search')
        return admitted
    if (v['fallback']!=shadow['fallback'] or bool(h['selected'] is not None)!=shadow['issued']
            or abs(shadow['probability']-v['support'])>1.e-7
            or (not v['fallback'] and admitted!=shadow['supported'])
            or (v['fallback'] and (admitted or v['kept']))
            or (shadow['selected'] and not shadow['supported'])):
        raise ValueError('Shadow decision and physical evidence disagree')
    return shadow['supported']


def support_row(key,source,z,plan,shadow=None):
    h = plan['horizon']
    v = h['vector']
    if v['generated']!=len(v['proposals']) or v['candidates']!=len(v['scores_mm']):
        raise ValueError('Invalid sweep dimensions')
    f = learn.features(source[1],z['observed'][0],z['goal'],source[2],plan['estimated_friction'],
                       scores_mm=v['scores_mm'],generated=v['generated'])
    return key,f,label(v,h,shadow)


def panels(inputs):
    rows,contexts,support = [],{},[]
    shadow = read(v108.ROOT/'shadow.json')
    for path,sha in shadow['inputs'].items():
        if digest(v108.ROOT/path)!=sha:
            raise ValueError('Stale V108 counterfactual audit')
    inputs['anchor/shadow.json'] = digest(v108.ROOT/'shadow.json')
    labels = {(q['split'],q['case']):q for q in shadow['cases']}
    if len(labels)!=108 or len(shadow['cases'])!=108:
        raise ValueError('Incomplete shadow evidence')
    for bench,block,count,modes in ((v104,'paired',22,('full',)),
                                     (v108,'paired',27,('full','v46')),
                                     (v108,'ablate',3,v108.BLOCKS['ablate'][2])):
        root = bench.ROOT
        hashes = read(root/'scores/sources.json')
        for s in SPLITS:
            folder = root/block/s
            scan = folder/'scan.npz'
            sha = digest(scan)
            if sha!=hashes[scan.relative_to(root).as_posix()]:
                raise ValueError('Changed observation geometry')
            inputs[scan.relative_to(REFERENCE).as_posix()] = sha
            with np.load(scan,allow_pickle=False) as z:
                tiles = tuple(z[f'cells_{i}'] for i in range(3))
            for i in range(count):
                key = (root.name if block=='paired' else 'ablate108',s,i)
                for mode in modes:
                    stem = folder/f'{mode}-{i:03d}'
                    log,z = load(stem,inputs,root,hashes)
                    if (log['mode'],log['split'],log['case'])!=(mode,s,i):
                        raise ValueError('Unexpected capture')
                    annotate = mode==('full' if block=='paired' else 'nofallback')
                    if len(z['actions'])<2 and not annotate:
                        continue
                    plan = log['plans'][1]
                    source = observation(z,plan,tiles)
                    if annotate:
                        check = labels.pop((s,i)) if bench is v108 and block=='paired' else None
                        support.append(support_row(key,source,z,plan,check))
                        if check is not None:
                            contexts[key] = source
                    if bench is v108 and len(z['actions'])>=2:
                        rows.append(sample(key,'v108' if block=='paired' else 'ablate108',source,log,z))
    if labels or len(support)!=208:
        raise ValueError('Missing pre-admission labels')
    return rows,contexts,support


def interventions(inputs,contexts):
    """V108 switched between two pools. Compare each branch to its own recorded plan."""
    origin = v108.ROOT
    root = origin/'forks'
    expected = read(root/'results.json')['files']
    design = read(root/'design.json')
    effects = read(root/'effects.json')
    for f in ('results','design'):
        sha = digest(root/(f+'.json'))
        if sha!=effects[f]:
            raise ValueError('Changed fallback design')
        inputs['anchor/forks/'+f+'.json'] = sha
    pairs = []
    for s in SPLITS:
        folder = root/s
        schedule = read(folder/'schedule.json')
        if (schedule!=design[s] or len(schedule['cases'])!=3
                or (folder/'complete.txt').read_text().strip()!='OK'):
            raise ValueError('Unverified fallback pair')
        for c in schedule['cases']:
            i = c['case']
            key = (origin.name,s,i)
            stem = origin/f'paired/{s}/full-{i:03d}'
            if inputs[stem.relative_to(REFERENCE).as_posix()]!=[c['hashes'][k] for k in ('npz','json')]:
                raise ValueError('Changed archival observation')
            original = read(stem.with_suffix('.json'))['plans'][1]
            arms = []
            for m,plan in [('factual',original),('alternative',c['counterfactual'])]:
                log,z = load(folder/f'{m}-{i:03d}',inputs,root,expected)
                if ((log['split'],log['case'],log['mode'],log['fork_index'])!=(s,i,m,1)
                        or log['plans'][1]['horizon']!=plan['horizon']):
                    raise ValueError('Mismatched forced action')
                if arms:
                    np.testing.assert_array_equal(start,z['state'][z['ticks'][1]])
                start = z['state'][z['ticks'][1]]
                arms.append(sample(key,'fork108',contexts[key],log,z))
            if np.array_equal(arms[0].action,arms[1].action):
                raise ValueError('Missing physical contrast')
            pairs.append(tuple(arms))
    return pairs


def build():
    rows,pairs,_,inputs = historical.build()
    if inputs!=read(v108.MODEL.parent/'training.json')['inputs']:
        raise ValueError('Historical archive changed')
    data,contexts,support = panels(inputs)
    fresh = interventions(inputs,contexts)
    fresh += branches(inputs,contexts,learn.DEST.parent/'explore',v108.ROOT,'v109',6)
    if (len({a.layout for a,b in fresh})!=36 or
            any(a.layout[2]>=22 for a,b in fresh if a.group=='v109')):
        raise ValueError('Overlapping or non-training queries')
    return rows+data+[r for ab in fresh for r in ab],pairs+fresh,support,inputs
