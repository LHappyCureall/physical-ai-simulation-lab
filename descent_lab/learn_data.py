"""V126. Historical V60–124 replay with measured matched continuations."""
import numpy as np

from guard_lab import early,early_data,robot as v124
from guard_lab.early_data import arrays,example,labels,partition
from object_lab.observations import digest
from pose_lab.audit import read
from tandem_lab.learn_data import load
from . import branches,checkpoint


def replay():
    rows,inputs = early_data.history()
    rows,pairs,report = early_data.branches(rows,inputs)
    prior = read(early.DEST/'training.json')
    if (prior['inputs']!=inputs or prior['branches']['files']!=report['files']
            or prior['hashes']['weights']!=digest(early.MODEL) or len(pairs)!=40):
        raise ValueError('V124 training history has changed')
    return rows,pairs,inputs


def recent(inputs):
    """Each V124 execution has the same partition as its matched controller."""
    rows = []
    base = v124.ROOT
    expected = read(base/'scores/sources.json')
    for split in v124.FAMILIES:
        for i in range(27):
            for mode in ('v120','full'):
                stem = base/f'paired/{split}/{mode}-{i:03d}'
                log,z = load(stem,inputs,base,expected)
                if (log['split'],log['case'],log['mode'])!=(split,i,mode):
                    raise ValueError('Mislabeled V124 trial')
                for j,y in labels(z).items():
                    rows.append(example(log,z,j,y,(base.name,split,i),4,mode))
    return rows


def interventions(rows,inputs):
    """Replace one historical outcome by two physically executed suffixes."""
    root = checkpoint.ROOT
    audit = read(root/'audit.json')
    expected = {(s,i) for s in v124.FAMILIES for i in range(branches.COUNT)}
    if (len(audit['rows'])!=len(expected) or audit['pairs']!=len(expected)
            or {(r['split'],r['case']) for r in audit['rows']}!=expected):
        raise ValueError('Incomplete intervention panel')
    pairs,roster,used = [],[],set()
    for entry in audit['rows']:
        s,i,index,t = (entry[k] for k in ('split','case','source','prefix'))
        key = (v124.ROOT.name,s,index)
        if (not 0<=index<22 or not entry['eligible'] or t not in (1,2)
                or entry['push']!=t+1 or key in used or entry['translation_mm']>.01
                or entry['rotation_deg']>.01 or entry['velocity_max']>1.e-5):
            raise ValueError('Unsafe, duplicated or withheld checkpoint')
        used.add(key)
        if (root/s/'complete.txt').read_text().strip()!='OK' or (root/s/'failed.txt').exists():
            raise ValueError('Incomplete rollout')
        meta = read(root/s/'manifest.json')
        source = checkpoint.source(s,index)
        h = source[0]['plans'][t]['horizon']
        if (digest(root/s/'manifest.json')!=audit['files'][s+'/manifest.json']
                or meta['sources'][i]!=index or meta['prefixes'][i]!=t
                or meta['source_sha256'][i]!=inputs[f'guard/paired/{s}/full-{index:03d}'][1]):
            raise ValueError('Changed restart provenance')
        pair,actions = [],[]
        for arm in branches.MODES:
            log,z = load(root/s/f'{arm}-{i:03d}',inputs,root,audit['files'])
            if (log['split'],log['case'],log['mode'],log['source'],log['prefix'])!=(s,i,arm,index,t):
                raise ValueError('Unexpected physical branch')
            joined,data = checkpoint.stitch(log,z,*source)
            pick = h['selected'] if arm=='stay' else meta['swaps'][i]
            if joined['plans'][t]['horizon']['selected']!=pick or entry[arm]['selected']!=pick:
                raise ValueError('Unexpected recorded command')
            pair.append(example(joined,data,t,labels(data)[t],key,4,arm,source))
            actions.append(data['actions'][t,:4])
        if np.max(abs(actions[1]-actions[0]))<.004-1.e-8:
            raise ValueError('Insufficient separation')
        pairs.append(tuple(pair))
        roster.append(dict(split=s,case=i,source=index,push=t+1,
                           stay=pair[0].y.tolist(),swap=pair[1].y.tolist()))
    removed = {(a.layout,a.push) for a,b in pairs}
    keep = [r for r in rows if not (r.arm=='full' and (r.layout,r.push) in removed)]
    if len(rows)-len(keep)!=len(pairs):
        raise ValueError('Missing or duplicated historical commands')
    return keep+[r for ab in pairs for r in ab],pairs,dict(
        audit=digest(root/'audit.json'),roster=roster,pairs=len(pairs))


def history():
    old,prior,inputs = replay()
    rows,pairs,branches = interventions(recent(inputs),inputs)
    return old+rows,prior,pairs,inputs,branches
