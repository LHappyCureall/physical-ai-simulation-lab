"""Package the V60 offline review and measured tabletop poses for GitHub Pages."""
from argparse import ArgumentParser
import json
import shutil
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from budget_lab import robot, score_report
from tools.continual_site import START
from tools.terminal_site import read, trace, REPO, WEB

ROOT = robot.ROOT
README = """# V60 results review

Run `python v60-review.zip` with Python 3.10+ to recount all 108 pairs
and eight five-controller ablation layouts. Add `--csv results.csv` to
write a new primary table. Extract the archive and open inspect.html
to explore the runs. The timings are the planner measurements recorded
during Isaac Sim execution. Camera replay requires a checkout.
See the [study](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/BUDGET_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def archive(*,root=ROOT,version=60,checker=score_report,info=README,package='budget_lab'):
    if version not in (60,64,68,72,76,80,84,88):
        raise ValueError('Unsupported review')
    checker.report(root)
    dest = REPO/f'examples/v{version}-review.zip'
    entry = START.replace('V52',f'V{version}').replace('from score_report',f'from {package}.score_report')
    members = {'__main__.py':entry.encode(),'README.md':info.encode(),
               'LICENSE':(REPO/'LICENSE').read_bytes(),
               'inspect.html':(root/'inspect.html').read_bytes(),
               'budget_lab/score_protocol.py':(REPO/'budget_lab/score_protocol.py').read_bytes()}
    if package!='budget_lab':
        key = package+'/score_protocol.py'
        members[key] = (REPO/key).read_bytes()
    extra = ('clearance_lab',) if version==68 else ()
    if version in (72,76,80,84,88):
        extra = ('fork_lab','clearance_lab')
        if version>=76:
            extra = ('cycle_lab',*extra)
        if version>=80:
            extra = ('stage_lab',*extra)
        if version==88:
            extra = ('bound_lab',*extra)
        members['rollout.json'] = (root/'rollout.json').read_bytes()
    for dependency in extra:
        key = dependency+'/score_protocol.py'
        members[key] = (REPO/key).read_bytes()
    for package in dict.fromkeys((package,*extra,'budget_lab','terminal_lab','continual_lab')):
        members[package+'/__init__.py'] = b''
        name = package+'/score_report.py'
        members[name] = (REPO/name).read_bytes()
    for f in ('paired','ablate','replay','summary'):
        name = f'scores/{f}.json'
        members[name] = (root/name).read_bytes()
    with ZipFile(dest,'w') as z:
        for name,content in members.items():
            z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED,compresslevel=6)
    print(dest,dest.stat().st_size)


def observed(folder, stem):
    arm = trace(folder/(stem+'.npz'))
    plan = read(folder/(stem+'.json'))['plans']
    actions = ['Reset','Probe']
    for p in plan[1:len(arm['poses'])-1]:
        actions.append('Neighbor' if p['horizon']['body'] else 'Target')
    if len(actions)!=len(arm['poses']):
        raise ValueError('Missing action on '+stem)
    arm['actions'] = actions
    return arm


def export():
    study = read(ROOT/'scores/paired.json')
    layouts, shapes, movies = [], {}, {}
    for split in robot.FAMILIES:
        shapes[split] = [(a*1000).round(4).tolist() for a in robot.arm_layout(split)]
        movies[split] = len(layouts)
        folder = ROOT/'paired'/split
        for i in range(robot.BLOCKS['paired'][1]):
            case = study['cases'][len(layouts)]
            if (case['split'],case['case'])!=(split,i):
                raise ValueError('Layout mismatch')
            arms = []
            for m in ('v46','full'):
                arm = observed(folder,f'{m}-{i:03d}')
                r = case[m]
                np.testing.assert_allclose(arm['mm'][-1],[r['final_mm'],r['peak_mm']],atol=.001,rtol=0.)
                if arm['ok']!=r['success'] or len(arm['actions'])!=len(r['strokes'])+1:
                    raise ValueError('Score mismatch')
                arms.append(arm)
            layouts.append(dict(split=split,index=i,arms=arms))
    for film in ('action','regression'):
        pick = read(ROOT/(film+'-pair.json'))['selection']
        j = next(i for i,r in enumerate(layouts) if (r['split'],r['index'])==(pick['split'],pick['case']))
        if [a['ok'] for a in layouts[j]['arms']] != [film=='regression',film=='action']:
            raise ValueError('Wrong outcome for '+film)
        movies[film] = j
    stats = [dict(passed=study[m]['successes'],breaches=study[m]['breaches'],
                  p95=study[m]['search']['p95_ms']) for m in ('v46','full')]
    result = dict(shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const budget60 = '+json.dumps(result,allow_nan=False,separators=(',',':'))+'\n'


def studio(root=ROOT,version=60):
    for s in ('low','high'):
        folder = root/'paired'/s/'frames'
        with np.load(folder.parent/'full-000.npz',allow_pickle=False) as z:
            ticks = z['studio_ticks']
            if len(ticks)!=len(list(folder.glob('*.jpg'))):
                raise ValueError('Missing camera frames')
            k = min(3,len(z['actions'])-1)
            poster = np.searchsorted(ticks,.58*z['ticks'][k+1]+.42*z['ticks'][k])
        shutil.copyfile(folder/f'{poster:05d}.jpg',WEB/f'v{version}-{s}.jpg')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate','15','-i',str(folder/'%05d.jpg'),
                        '-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','17',
                        '-movflags','+faststart',str(WEB/f'v{version}-{s}.mp4')],check=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--studio',action='store_true',help='Encode two hero clips from the studio capture')
    if parser.parse_args().studio:
        studio()
    else:
        archive()
        (WEB/'budget-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v60-'+name))
