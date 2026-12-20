"""Export the full 240 Hz XY traces and original timing samples to an offline Python ZIP."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from pose_lab.audit import read
from object_lab.observations import digest

ROOT = Path(__file__).resolve().parents[1]


def build(root, dst):
    evidence = read(root/'scores/paired.json')
    hashes = read(root/'scores/sources.json')
    trace = bytearray()
    data = dict(trials={}, check={}, paired_sha256=digest(root/'scores/paired.json'))
    for name, mode in (('V46','v46'),('V48','full')):
        rows = data['trials'][name] = []
        for case in evidence['cases']:
            s,i = case['split'], case['case']
            base = root/'paired'/s/f'{mode}-{i:03d}'
            for suffix in ('.npz','.json'):
                path = base.with_suffix(suffix)
                if digest(path) != hashes[path.relative_to(root).as_posix()]:
                    raise ValueError(path)
            with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
                xy, goal = z['state'][:,:,:2], z['goal'].tolist()
                if xy.shape[1:] != (3,2) or not np.isfinite(xy).all() or int(z['hz']) != 240:
                    raise ValueError('Missing centers or wrong sample rate')
            plans = read(base.with_suffix('.json'))['plans']
            times = [p['planning_ms'] for p in plans[1:] if 'horizon' in p]
            if times != [v['planning_ms'] for v in case[mode]['searches']]:
                raise ValueError('Search alignment mismatch')
            trace.extend(xy.astype('<f4').tobytes())
            rows.append(dict(id=f'{s}-{i:03d}',ticks=len(xy),goal=goal,search_ms=times))
        m = evidence[mode]
        data['check'][name] = [m['successes'],m['within_10_mm'],m['breaches'],round(m['search']['p95_ms'],2)]
    data['motion_sha256'] = hashlib.sha256(trace).hexdigest()
    with ZipFile(dst,'w') as z:
        for name, content in [('__main__.py',(ROOT/'examples/franka/score.py').read_bytes()),
                              ('LICENSE',(ROOT/'LICENSE').read_bytes()),
                              ('REUSE.md',(ROOT/'docs/REUSE.md').read_bytes()),
                              ('README.md',(ROOT/'examples/franka/README.md').read_bytes()),
                              ('trials.json',json.dumps(data,allow_nan=False).encode()),
                              ('xy.bin',bytes(trace)), ('inspect.html',(root/'inspect.html').read_bytes())]:
            z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED,compresslevel=6)
    print(dst.name, dst.stat().st_size)


if __name__ == '__main__':
    build(ROOT/'reference/return',ROOT/'examples/franka-starter.zip')
