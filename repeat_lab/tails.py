"""Locate high-error four-step sequences and measure tilt from physical quaternions."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from object_lab.score import save
from pose_lab.audit import read, compare


def analyze(root,publish=False):
    audit = read(root/'rollout.json')['paired']['full']
    rows = []
    for c in audit['cases']:
        if not c['windows'] or len(c['windows'][0]['steps'])!=4:
            continue
        s,i = c['split'],c['case']
        steps = c['windows'][0]['steps']
        w = steps[-1]
        with np.load(root/'paired'/s/f'full-{i:03d}.npz') as z:
            rot = Rotation.from_quat(z['state'][:,0,3:7]).as_matrix()
            tilt = np.rad2deg(np.arccos(rot[:,2,2].clip(-1,1)))
            yaw = np.rad2deg(np.arctan2(rot[:,1,0],rot[:,0,0]))[z['ticks']]
        rows.append(dict(split=s,case=i,yaw_deg=yaw.tolist(),peak_tilt_deg=float(tilt.max()),
                         error_deg=w['rotation_after_deg'],predicted_severe=w['tail_prob'],
                         errors_by_horizon=[t['rotation_after_deg'] for t in steps]))
    four = audit['reference']['all']['4']
    if len(rows)!=four['windows']:
        raise ValueError('Missing eligible sequence')
    np.testing.assert_allclose(np.mean([r['error_deg'] for r in rows]),four['rotation_deg']['after'])
    total = sum(r['error_deg'] for r in rows)
    severe = [r for r in rows if r['error_deg']>30.]
    result = dict(windows=len(rows),above_30=len(severe),
                  fraction_of_error=sum(r['error_deg'] for r in severe)/total if total else 0.,
                  rows=sorted(rows,key=lambda r:-r['error_deg']))
    dest = root/'scores/tails.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'tail measurements')
    print(result['windows'],result['above_30'],result['fraction_of_error'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    analyze(**vars(cli.parse_args()))
