"""Rebuild the paired V172 table locally, or run its small standalone ZIP."""
from argparse import ArgumentParser
import csv
import json
from math import comb, floor, isfinite
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

SCENES = ('low','high','west','east')
MODES = ('v148','v168','full')


def percentile(values,q=.95):
    v = sorted(values)
    if not v or not all(map(isfinite,v)):
        raise ValueError('Missing observations')
    a = (len(v)-1)*q
    i = floor(a)
    return v[i]+(a-i)*(v[min(i+1,len(v)-1)]-v[i])


def verdict(measurement,goal,drift):
    values = (measurement['final_mm'],measurement['peak_mm'],goal,drift)
    if not all(isfinite(x) and x>=0. for x in values):
        raise ValueError('Invalid metric')
    return values[0]<=goal and values[1]<=drift


def evaluate(rows,goal=10.,drift=20.):
    keys = {(s,i) for s in SCENES for i in range(27)}
    if len(rows)!=len(keys) or {(r['split'],r['case']) for r in rows}!=keys:
        raise ValueError('Expected all 108 unique layouts')
    if len({r['probe'] for r in rows})!=len(rows):
        raise ValueError('Duplicate physical probe')
    result = []
    for r in rows:
        row = {k:r[k] for k in ('split','case','first','braked','retimed','extra','rotation_deg')}
        if r['first'] not in MODES or (row['rotation_deg'] is not None and not 0.<=row['rotation_deg']<=180.):
            raise ValueError('Invalid order or angle')
        for m in MODES:
            data = r[m]
            if not 1<=len(data['ms'])<=5 or not all(isfinite(t) and t>0. for t in data['ms']):
                raise ValueError('Invalid planning time')
            row[m+'_pass'] = int(verdict(data,goal,drift))
            row[m+'_breach'] = int(data['peak_mm']>drift)
            for field in ('final_mm','peak_mm'):
                row[m+'_'+field] = data[field]
        result.append(row)
    return result


def contrasts(output,m):
    a,b = m+'_pass','full_pass'
    wins = sum(r[b]>r[a] for r in output)
    losses = sum(r[b]<r[a] for r in output)
    n = wins+losses
    return wins,losses,min(1.,sum(comb(n,k) for k in range(min(wins,losses)+1))*2./2**n)


def report(rows,goal,drift,out):
    output = evaluate(rows,goal,drift)
    print('V172 recorded motions, goal <=',goal,'mm, neighbor drift <=',drift,'mm')
    print('Full is V172. Changing limits only rescored the recorded motions.')
    for name in ('all',*SCENES):
        subset = [r for r in output if name=='all' or name==r['split']]
        for m in MODES:
            times = [t for r in rows if name=='all' or name==r['split'] for t in r[m]['ms']]
            print(name,m,sum(r[m+'_pass'] for r in subset),'/',len(subset),'breaches',
                  sum(r[m+'_breach'] for r in subset),'P95 %.2f ms'%percentile(times),len(times),'calls')
    for k in MODES[:-1]:
        print('V172 gains, losses and two-sided McNemar p vs',k,*contrasts(output,k))
    angles = [r['rotation_deg'] for r in output if r['rotation_deg'] is not None]
    if angles:
        print('Open four-step SO(3)',len(angles),'windows, mean %.3f deg'%(sum(angles)/len(angles)),
              'P95 %.3f deg'%percentile(angles),'under 10',sum(a<10 for a in angles))
    print('Trials with path braking',sum(r['braked'] for r in rows),
          'Retimed images',sum(r['retimed'] for r in rows),'of',sum(r['extra'] for r in rows))
    if out:
        with out.open('x',encoding='utf8',newline='') as stream:
            table = csv.DictWriter(stream,fieldnames=output[0])
            table.writeheader()
            table.writerows(output)


def build(root,dest):
    import numpy as np
    from object_lab.observations import digest
    from pose_lab.audit import read
    src = read(root/'scores/sources.json')
    study = read(root/'scores/paired.json')['cases']
    meta = read(root/'scores/summary.json')['paired']
    angles = {(r['split'],r['case']):r['open_deg'] for r in read(root/'uncertainty.json')['adaptive']['rows']}
    rows = []
    for s in study:
        k,i = s['split'],s['case']
        row = dict(split=k,case=i,first=s['first'],probe=s['full']['probe'],rotation_deg=angles.pop((k,i),None))
        for mode in MODES:
            stem = root/'paired'/k/f'{mode}-{i:03d}'
            for ext in ('.npz','.json'):
                p = stem.with_suffix(ext)
                if digest(p)!=src[p.relative_to(root).as_posix()]:
                    raise ValueError('Altered raw input')
            log = read(stem.with_suffix('.json'))
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                xy = z['state'][:,:,:2].astype(float)
                final = float(1000.*np.linalg.norm(z['goal']-xy[-1,0]))
                peak = float(1000.*np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max())
                if mode=='full':
                    if (len(z['actions'])==5)!=(row['rotation_deg'] is not None):
                        raise ValueError('Unmatched four-step window')
                    e = [e for g in log['events'] for e in g]
                    row.update(braked=bool(len(z.get('brake_path',[]))),retimed=sum(t['retimed'] for t in e),
                               extra=sum(t['extra_frame'] for t in e))
            if s[mode]['probe']!=row['probe']:
                raise ValueError('Mismatched probes')
            row[mode] = dict(final_mm=final,peak_mm=peak,ms=[p['planning_ms'] for p in log['plans']])
        rows.append(row)
    out = evaluate(rows)
    for mode in MODES:
        if (sum(r[mode+'_pass'] for r in out)!=meta[mode]['successes']
                or sum(r[mode+'_breach'] for r in out)!=meta[mode]['breaches']
                or abs(percentile(t for r in rows for t in r[mode]['ms'])-meta[mode]['p95_ms'])>1.e-7):
            raise ValueError('Disagreement with official metrics')
    if angles:
        raise ValueError('Surplus endpoints')
    with ZipFile(dest,'x') as z:
        z.writestr(ZipInfo('__main__.py'),Path(__file__).read_bytes().replace(b'\r\n',b'\n'),compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo('results.json'),json.dumps(rows,allow_nan=False).encode(),compress_type=ZIP_DEFLATED)
    print(digest(dest))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--goal-mm',type=float,default=10.)
    p.add_argument('--drift-mm',type=float,default=20.)
    args = p.parse_args()
    if args.build:
        build(args.build,Path('examples/v172-review.zip'))
    else:
        with ZipFile(sys.argv[0]) as archive:
            report(json.loads(archive.read('results.json')),args.goal_mm,args.drift_mm,args.csv)
