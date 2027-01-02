"""V176 supplemental film. Both admitted fourth-push starts, first repeat of each."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw
from object_lab.observations import digest
from pose_lab.audit import read
from regain_lab import robot
from tools.regain_priority import DEST,load,through
from tools.regain_video import (panel,header,label,turns,encode,bounds,WEB,SIZE,
                                BG,WHITE,NAVY,INK,INDIGO,TEAL,GOLD,MINT)
from tools.repeat_video import signals


def study():
    evidence = read(DEST/'audit.json')
    cases = []
    ticks = []
    for s in ('west','east'):
        rows = [r for r in evidence['rows'] if r['split']==s and not r['repeat']]
        if len(rows)!=2 or [r['executed'] for r in rows]!=[False,True]:
            raise ValueError('Unexpected priority decisions')
        items = []
        for r in rows:
            stem = DEST/s/f"full-{r['slot']:03d}"
            for ext in ('.npz','.json'):
                p = stem.with_suffix(ext)
                if digest(p)!=evidence['files'][p.relative_to(DEST).as_posix()]:
                    raise ValueError('Changed supplementary input')
            z,log = load(stem,(s,r['slot'],'full'))
            items.append(dict(z=z,curves=signals(z),turns=turns(z)))
        a,b = (i['z'] for i in items)
        through(a,b,3)
        start = int(a['ticks'][3])
        last = max(len(x['phase']) for x in (a,b))
        j = len(cases)
        cases.append((s,rows,items,bounds(items),start,last))
        ticks += [(j,t) for t in range(start-96,last,4)]+[(j,last)]*38
    return cases,ticks


def draw(case,t):
    s,rows,items,scale,start,last = case
    im = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(im)
    header(d,'Should Franka prioritize a short push?',f"{s.title()} {rows[0]['case']:03d}    /    {t/240:.3f} s")
    for j,(a,tag,color) in enumerate(zip(items,('MPC','Short'),(INDIGO,TEAL),strict=True)):
        x = 50+j*925
        panel(im,a,x,t,robot.arm_layout(s),scale,tag,color)
        d.rectangle((x+146,162,x+500,208),fill=WHITE)
        label(d,x+155,185,('Original ranking','Short push first')[j],23,INK,1)
    d.rounded_rectangle((50,706,1870,1013),17,fill=NAVY)
    label(d,78,748,'Distance to goal    /    mm',24,WHITE,1)
    label(d,1830,748,'Push 4 begins from identical measured states',22,WHITE,0,'rm')
    upper = max(20.,max(a['curves'][0][start-96:].max() for a in items)*1.06)
    def point(v,y):
        return (127+1390*(v-start+96)/(last-start+96),963-165*y/upper)
    for y in (0.,10.,upper):
        x0,y0 = point(start-96,y)
        d.line((x0,y0,1517,y0),fill=GOLD if y==10. else '#587388',width=2)
        label(d,110,y0,f'{y:.0f}',18,WHITE,2,'rm')
    for j,(a,c) in enumerate(zip(items,('#afbdff',MINT))):
        curve = a['curves'][0]
        k = min(t,len(curve)-1)
        path = [point(v,curve[v]) for v in range(start-96,k+1)]
        if len(path)>1:
            d.line(path,fill=c,width=4)
        x,y = path[-1]
        d.ellipse((x-6,y-6,x+6,y+6),fill=c)
        label(d,1550,835+j*76,('MPC','Short')[j],22,c,1)
        label(d,1830,835+j*76,f'{curve[k]:.2f} mm',24,c,2,'rm')
    label(d,51,1048,'Supplementary replay    /    First of two repetitions    /    Shorter recording holds its last pose',21,INK)
    label(d,1870,1048,'END' if t==last else '240 Hz    /    0.5×',21,TEAL,1,'rm')
    return im


def run(publish=False,ffmpeg='ffmpeg'):
    cases,ticks = study()
    first = int(cases[0][4])
    meta = dict(fps=30,poster_index=ticks.index((0,first+280)),frames=len(ticks),
                source=digest(DEST/'audit.json'),ticks=ticks)
    path = DEST/'movie.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        with TemporaryDirectory() as tmp:
            encode(Path(tmp),'priority',meta,ticks,lambda k:draw(cases[k[0]],k[1]),ffmpeg)
            for ext in ('mp4','png'):
                with (WEB/f'v176-priority.{ext}').open('xb') as target:
                    with (Path(tmp)/f'film-priority.{ext}').open('rb') as source:
                        shutil.copyfileobj(source,target)
            path.write_text(json.dumps(meta,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    for ext in ('mp4','png'):
        meta[ext+'_sha256'] = digest(WEB/f'v176-priority.{ext}')
    if read(path)!=json.loads(json.dumps(meta)):
        raise ValueError('Changed supplementary video')
    proc = subprocess.run([ffmpeg,'-nostdin','-v','error','-xerror','-threads','1','-i',
                           str(WEB/'v176-priority.mp4'),'-progress','pipe:1','-f','null','-'],
                           stdout=subprocess.PIPE,check=True,text=True)
    frames = [int(v[6:]) for v in proc.stdout.splitlines() if v.startswith('frame=')]
    if frames[-1]!=len(ticks):
        raise ValueError('Wrong length')
    print(frames[-1],'verified frames')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--ffmpeg',default='ffmpeg')
    run(**vars(cli.parse_args()))
