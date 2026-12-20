"""Export measured V56 poses for the website and a standard-library audit ZIP."""
from argparse import ArgumentParser
from pathlib import Path
import json
import shutil
import subprocess
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

import numpy as np
from scipy.spatial.transform import Rotation

from terminal_lab import robot, score_report
from tools.continual_site import START


ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
README = """# V56 results review

Run `python v56-review.zip` with Python 3.10+ to recount 108 primary pairs
and the five-controller ablation study. Add `--csv results.csv` to write a
new table. Extract the archive and open inspect.html to explore every trial.
Times are the recorded planner measurements. Reproducing sensor replay or
running new simulations requires a checkout. See the
[study](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/TERMINAL_RESULTS.md)
and [reuse guide](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def read(path):
    return json.loads(path.read_bytes())


def archive():
    score_report.report(ROOT)
    dst = REPO/'examples/v56-review.zip'
    members = {'__main__.py':START.replace('V52','V56').encode(),'README.md':README.encode(),
               'score_report.py':(REPO/'terminal_lab/score_report.py').read_bytes(),
               'continual_lab/__init__.py':b'',
               'continual_lab/score_report.py':(REPO/'continual_lab/score_report.py').read_bytes(),
               'LICENSE':(REPO/'LICENSE').read_bytes(),
               'inspect.html':(ROOT/'inspect.html').read_bytes()}
    for f in ('paired','ablate','replay','summary'):
        name = f'scores/{f}.json'
        members[name] = (ROOT/name).read_bytes()
    with ZipFile(dst,'w') as z:
        for name,content in members.items():
            z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED,compresslevel=6)
    print(dst,dst.stat().st_size)


def trace(path):
    """One frame per completed push. Peak uses every physics sample."""
    with np.load(path,allow_pickle=False) as z:
        times,states,goal = z['ticks'],z['state'].astype(float),z['goal']
    poses = states[times]
    axes = Rotation.from_quat(poses[:,:,3:7].reshape(-1,4)).as_matrix()
    yaw = np.arctan2(axes[:,1,0],axes[:,0,0]).reshape(len(times),3)
    pos = (poses[:,:,:2]-goal)*1000.
    peak = np.maximum.accumulate(1000*np.linalg.norm(
        states[:,1:,:2]-states[0,1:,:2],axis=2).max(1))[times]
    miss = np.linalg.norm(pos[:,0],axis=1)
    metrics = np.stack((miss,peak),axis=1)
    frames = np.dstack((pos,yaw)).reshape(len(times),-1)
    return dict(poses=frames.round(4).tolist(),mm=metrics.round(4).tolist(),
                ok=bool(miss[-1]<=10 and peak[-1]<=20))


def export(limit=None):
    study = read(ROOT/'scores/paired.json') if limit is None else None
    layouts = []
    shapes = {}
    for split in ('low','high'):
        shapes[split] = [(a*1000).round(4).tolist() for a in robot.arm_layout(split)]
        for i in range(54 if study else limit):
            folder = ROOT/'paired'/split
            arms = [trace(folder/f'{name}-{i:03d}.npz') for name in ('v46','full')]
            if study:
                case = study['cases'][len(layouts)]
                if (case['split'],case['case'])!=(split,i):
                    raise ValueError('Layout order mismatch')
                for q,m in zip(arms,('v46','full')):
                    np.testing.assert_allclose(q['mm'][-1],[case[m]['final_mm'],case[m]['peak_mm']],
                                               atol=.001,rtol=0.)
                    if q['ok']!=case[m]['success']:
                        raise ValueError('Pass label mismatch')
            layouts.append(dict(split=split,index=i,arms=arms))
    result = dict(shapes=shapes,layouts=layouts)
    if study:
        result['stats'] = [dict(passed=study[m]['successes'],breaches=study[m]['breaches'],
                                p95=study[m]['search']['p95_ms']) for m in ('v46','full')]
    return 'const terminal56 = '+json.dumps(result,allow_nan=False,separators=(',',':'))+'\n'


def studio():
    for s in ('low','high'):
        folder = ROOT/'paired'/s/'frames'
        with np.load(folder.parent/'full-000.npz',allow_pickle=False) as z:
            ticks = z['studio_ticks']
            if len(ticks)!=len(list(folder.glob('*.jpg'))):
                raise ValueError('Missing camera frames')
            poster = np.searchsorted(ticks,.5*(z['ticks'][3]+z['ticks'][4]))
        shutil.copyfile(folder/f'{poster:05d}.jpg',WEB/f'v56-{s}.jpg')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate','15','-i',str(folder/'%05d.jpg'),
                        '-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','17',
                        '-movflags','+faststart',str(WEB/f'v56-{s}.mp4')],check=True)
        for suffix in ('.mp4','.png'):
            name = s+'-pair'+suffix
            shutil.copyfile(ROOT/name,WEB/('v56-'+name))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--studio',action='store_true',help='Export the two live camera clips')
    parser.add_argument('--preview',type=int,help='Write a partial scene file under runs for local QA')
    args = parser.parse_args()
    if args.studio:
        studio()
    elif args.preview:
        (REPO/'runs/partial56.js').write_text(export(args.preview),encoding='utf8',newline='\n')
    else:
        archive()
        (WEB/'scenes.js').write_text(export(),encoding='utf8',newline='\n')
        for film in ('action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v56-'+name))
