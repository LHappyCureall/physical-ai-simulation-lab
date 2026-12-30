"""Build an offline Python zipapp, or recount V148 from its portable table."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import ceil,floor,hypot,isfinite
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED


def p95(values):
    v = sorted(values)
    pos = (len(v)-1)*.95
    return v[floor(pos)]+(pos-floor(pos))*(v[ceil(pos)]-v[floor(pos)])


def review(rows,radius=10.,limit=20.):
    if not all(isfinite(v) and v>=0 for v in (radius,limit)):
        raise ValueError('Use finite, nonnegative tolerances')
    ids = {(r['split'],r['case']) for r in rows}
    if len(rows)!=108 or ids!={(s,i) for s in ('low','high','west','east') for i in range(27)}:
        raise ValueError('Expected exactly 27 cases per scene')
    out = []
    for row in rows:
        line = {k:row[k] for k in ('split','case','first')}
        for key in ('v144','full'):
            a = row[key]
            if a['probe']!=row['full']['probe']:
                raise ValueError('Mismatched physical starts')
            final = hypot(*a['residual_mm'])
            peak = max(a['peak_mm'])
            line.update({key+'_final_mm':final,key+'_peak_mm':peak,key+'_pass':final<=radius and peak<=limit,
                         key+'_side_mm':a['side_mm'],key+'_probe_sha256':a['probe'],
                         key+'_calls':len(a['profile']),key+'_strokes':len(a['effects'])})
        line['early_pushes'] = sum(e['early'] is not None for e in row['full']['effects'])
        line['lateral_pushes'] = sum(e['side'] is not None for e in row['full']['effects'])
        out.append(line)
    return out


def build(root,dest):
    import numpy as np
    cases = json.loads((root/'scores/paired.json').read_text(encoding='utf8'))['cases']
    for c in cases:
        for key in ('v144','full'):
            path = root/'paired'/c['split']/f"{key}-{c['case']:03d}.npz"
            with np.load(path) as z:
                xy = z['state'][:,:,:2].astype(float)
                error = 1000*(xy[-1,0]-z['goal'])
                peak = np.linalg.norm(1000*(xy[:,1:]-xy[0,1:]),axis=-1).max(axis=0)
            data = c[key]
            if abs(np.linalg.norm(error)-data['final_mm'])>1.e-7 or abs(peak.max()-data['peak_mm'])>1.e-7:
                raise ValueError('Bad score')
            data.update(residual_mm=error.tolist(),peak_mm=peak.tolist())
    rows = review(cases)
    if any(r[k+'_pass']!=c[k]['success'] for c,r in zip(cases,rows) for k in ('v144','full')):
        raise ValueError('Threshold mismatch')
    with ZipFile(dest,'x') as f:
        for name,buf in [('__main__.py',Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
                         ('results.json',json.dumps(cases,allow_nan=False,separators=(',',':')).encode())]:
            f.writestr(ZipInfo(name),buf,compress_type=ZIP_DEFLATED)
    print(sha256(dest.read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build',type=Path,metavar='CAPTURES')
    cli.add_argument('--csv',type=Path)
    cli.add_argument('--goal-mm',type=float,default=10.)
    cli.add_argument('--drift-mm',type=float,default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build,Path('examples/v148-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    out = review(cases,args.goal_mm,args.drift_mm)
    print('Recorded motions with tolerances in mm',args.goal_mm,args.drift_mm)
    for key in ('v144','full'):
        latencies = [t for c in cases for t in c[key]['profile']]
        print(key,'passes',sum(r[key+'_pass'] for r in out),'of',len(out),
              'P95',round(p95(latencies),2),'ms over',len(latencies),'calls')
    print('Gained',sum(r['full_pass'] and not r['v144_pass'] for r in out),
          'lost',sum(r['v144_pass'] and not r['full_pass'] for r in out))
    if args.csv:
        with args.csv.open('x',newline='',encoding='utf8') as file:
            writer = csv.DictWriter(file,fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)


if __name__=='__main__':
    main()
