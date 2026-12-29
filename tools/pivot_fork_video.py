"""Encode three Isaac Sim state replays with measured trajectories on one clock."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,digest,save,camera_digest
from pivot_fork_render import TRACKS,sample_ticks,select
from pose_lab.audit import read
from tools.sequence_video import font

BG,INK,MUTED = '#0d1b2a','#f3f7ff','#b2c6db'
MINT,RED = '#66ebc1','#ff907e'
COLORS = ['#ffc76c','#c5b4ff',MINT]
TITLE = ['Right   /   −4 mm','Original   /   0 mm','Left   /   +4 mm']


def timeline(rows):
    end = max(r['end'] for r in rows.values())
    ticks = sample_ticks(dict(end=end))
    for r in rows.values():
        if set(sample_ticks(r))!={min(t,r['end']) for t in ticks}:
            raise ValueError('Track cannot align with scene clock')
    return ticks


def frame(rows,t,photos):
    im = Image.new('RGB',(1920,1080),BG)
    draw = ImageDraw.Draw(im)
    def label(x,y,value,size,color=INK,weight=1,anchor='lm'):
        draw.text((x,y),value,font=font(size,weight),fill=color,anchor=anchor)
    label(36,41,'PHYSICAL AI SIMULATION LAB     /     V133     /     FRANKA',20,MINT)
    label(36,98,'One checkpoint, three ways to push',46)
    label(1884,41,'ISAAC SIM    /    LOW 016    /    DEVELOPMENT',19,MUTED,1,'rm')
    speed = '4× slower' if 240<=t<396 else 'State replay'
    label(1884,97,f'{speed}     /     {t/HZ:.2f} s',32,INK,1,'rm')
    end = max(r['end'] for r in rows.values())
    draw.line((36,149,1884,149),'#2e445a',3)
    draw.line((36,149,36+1848*t/end,149),MINT,4)
    for j,(key,r) in enumerate(rows.items()):
        x = 36+622*j
        c = COLORS[j]
        i = min(t,r['end'])
        done = i==r['end']
        ok = r['miss'][i]<=10. and r['peak'][i]<=20.
        label(x,197,TITLE[j],29,c)
        stage = ('Pass' if ok else 'Fail') if done else 'Push '+str(2+np.searchsorted(r['ticks'][1:],i,side='right')+1)
        label(x+604,197,stage,24,(MINT if ok else RED) if done else MUTED,1,'rm')
        im.paste(photos[key].resize((604,340),Image.Resampling.LANCZOS),(x,232))
        draw.rectangle((x,586,x+603,931),fill='#14293e')
        for y,name,values,limit in [(622,'Goal distance','miss',10.),(784,'Peak neighbor drift','peak',20.)]:
            a = r[values]
            label(x+20,y,name,22)
            label(x+583,y,f'{a[i]:.2f} mm',25,MINT if a[i]<=limit else RED,1,'rm')
            scale = max(limit*1.35,1.06*max(z[values].max() for z in rows.values()))
            y0 = y+117
            def pos(v):
                return y0-82*v/scale
            draw.line((x+22,y0,x+580,y0),'#496077',2)
            for u in range(0,488,13):
                draw.line((x+22+u,pos(limit),x+29+u,pos(limit)),MUTED,1)
            label(x+582,pos(limit),f'{limit:g} mm',16,MUTED,1,'rm')
            def point(k):
                return (x+22+487*k/end,pos(a[k]))
            if i:
                draw.line([point(k) for k in [*range(0,i,3),i]],c,4)
            u,v = point(i)
            draw.ellipse((u-5,v-5,u+5,v+5),fill=c)
    if t<240:
        note='Franka starts from the same measured state after push two. Only the third push endpoint changes.'
    elif t<396:
        note='Each offset is perpendicular to the original command. Contact start, duration and feedback law stay fixed.'
    elif t<end:
        note='Each branch replans from its own RGB-D observations. The drift limit still includes the first two pushes.'
    else:
        note='Only the left offset passes here. The other 23 checkpoints test whether this choice works elsewhere.'
    label(36,1004,note,28,INK,0)
    return im


def clock(rows):
    ticks = timeline(rows)
    return dict(fps=FPS,frames=len(ticks)+5*FPS,poster_tick=330,slow_ticks=[240,396])


def validate(report,rows,meta):
    if report['selection']!=meta or report['physics_steps']!=0 or set(report['capture'])!=set(TRACKS):
        raise ValueError('Unexpected capture')
    for m,r in rows.items():
        q = report['capture'][m]
        if q['ticks']!=sample_ticks(r) or not 0<=q['max_tcp_error_mm']<=.10:
            raise ValueError('Mismatched tool path or clock')
    if not meta['audit']['left']['success'] or any(meta['audit'][m]['success'] for m in ('right','center')):
        raise ValueError('Unexpected finish, select a new caption')


def run(root,capture=None,out=None):
    dest = out or root.parent
    dest.mkdir(exist_ok=True,parents=True)
    mp4,poster,receipt = [dest/('branch-pair.'+x) for x in ('mp4','png','json')]
    rows,meta = select(root)
    report = read(capture/'capture.json' if capture else receipt)
    validate(report,rows,meta)
    if capture:
        if any(p.exists() for p in (mp4,poster,receipt)):
            raise FileExistsError('Choose a new output folder')
        for m,r in rows.items():
            if camera_digest(capture/'frames'/m,sample_ticks(r))!=report['capture'][m]['sha256']:
                raise ValueError('Frames changed')
        args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
                '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
                '-crf','16','-movflags','+faststart',str(mp4)]
        ticks = timeline(rows)
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            for t in ticks:
                photos = {}
                for m,r in rows.items():
                    with Image.open(capture/'frames'/m/f"{min(t,r['end']):05d}.png") as img:
                        photos[m] = img.convert('RGB')
                panel = frame(rows,t,photos)
                if t==330:
                    panel.save(poster)
                data = panel.tobytes()
                for _ in range(1+(3*FPS if t==ticks[-1] else 2*FPS if t==330 else 0)):
                    proc.stdin.write(data)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Encoding failed')
        report.update(video=clock(rows),checksums={p.name:digest(p) for p in (mp4,poster)})
        save(receipt,report)
    if (report['checksums']!={p.name:digest(p) for p in (mp4,poster)}
            or report['video']!=clock(rows)):
        raise ValueError('Changed video or clock')
    print(report['video'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path,nargs='?')
    cli.add_argument('--out',type=Path)
    run(**vars(cli.parse_args()))
