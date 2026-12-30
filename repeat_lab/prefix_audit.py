"""Independent comparison with uninterrupted delivery of the same two strokes."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from .tape_audit import ROOT,robot,read,compare,digest,streams,distance


def audit(root=ROOT,publish=False):
    rows = []
    for split in robot.FAMILIES:
        folder = root/'prefix'/split
        m = read(folder/'manifest.json')
        if (m['order']!=['live','prefix','prefix','prefix'] or m['split']!=split or m['hz']!=240 or
                (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
            raise ValueError('Incomplete comparison')
        for i in range(3):
            path = folder/f'prefix-{i:03d}.npz'
            with np.load(path) as z:
                f = dict(z)
            with np.load(root/'tapes'/split/f'tape-{i:03d}.npz') as old:
                np.testing.assert_array_equal(f['commands'],old['commands'])
            start = {k[5:]:v[0] for k,v in f.items() if k.startswith('init_')}
            trials = streams(f,start,f['drive'][0])
            if len(trials)!=4 or not np.isfinite(f['drive']).all():
                raise ValueError('Incomplete suffixes')
            for k,v in start.items():
                for s in f['init_'+k]:
                    np.testing.assert_array_equal(s,v)
            np.testing.assert_array_equal(start['state'],f['prefix_state'][-1])
            rows.append(dict(split=split,case=i,sha256=digest(path),probe=len(f['prefix_drive']),
                             ticks=len(f['drive'][0]),vs_live=[distance(trials[0],r) for r in trials[1:]]))
    checks = [d for row in rows for d in row['vs_live']]
    summary = dict(exact=sum(d['exact'] for d in checks),repeats=len(checks),
                   peak_mm=max(d['max_mm'] for d in checks),peak_deg=max(d['max_deg'] for d in checks),
                   equal_impulses=sum(d['impulses_equal'] for d in checks))
    result = dict(summary=summary,rows=rows)
    dest = root/'prefix.json'
    if publish:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        compare(result,read(dest),'prefix')
    print(summary)
    return result


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--publish',action='store_true')
    audit(**vars(p.parse_args()))
