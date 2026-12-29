"""Compose the V128 practice approach using the original Isaac studio exposures."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from pose_lab.audit import read
from tools.sequence_video import font,BG,EDGE,INK,MINT,SUB,YELLOW,RED


def frame(image,z,evidence,t,hold=False):
    canvas = Image.new('RGB',(1600,900),BG)
    d = ImageDraw.Draw(canvas)
    def text(x,y,msg,color=INK,size=24,weight=1,anchor='lm'):
        d.text((x,y),msg,font=font(size,weight),fill=color,anchor=anchor)
    checks = evidence['checks']
    known = [f for f in checks if f['tick']<=t]
    color = MINT if not known or not known[-1]['retreat'] else YELLOW
    text(40,35,'PHYSICAL AI SIMULATION LAB   /   FRANKA    +    ISAAC SIM',MINT,19,2)
    text(1560,35,'V128   /   LOW 016    +    FIFTH PUSH',SUB,19,2,'rm')
    text(40,92,'A second chance before contact',INK,42)
    text(1560,92,f"{t/240:.2f} s   ·   "+('Paused' if hold else 'Studio capture'),SUB,21,2,'rm')
    d.line((40,142,1560,142),fill=EDGE,width=3)
    d.line((40,142,40+1520*t/evidence['ticks'],142),fill=MINT,width=3)
    canvas.paste(image,(40,165))
    left = 1030
    text(left,184,'PREFLIGHT  /  RGB-D',SUB,19,2)
    if known:
        c = known[-1]
        roi = Image.fromarray(z['pre_rgb'][len(known)-1].astype(np.uint8))
        roi.thumbnail((490,230))
        canvas.paste(roi,(int(1290-roi.width/2),213))
        text(left,476,'Withdraw' if c['retreat'] else 'Approach accepted',color,30)
        target = int(np.argmin(c['gap_mm']))
        for k,(label,value) in enumerate([('Nearest body',['target','red','green'][target]),
                ('Expected gap',f"{min(c['gap_mm']):.2f} mm"),
                ('Required gap',f"{c['limits_mm'][target]:.2f} mm"),
                ('Candidate',str(c['index']+1))]):
            text(left,530+45*k,label,SUB,21)
            text(1550,530+45*k,value,INK,22,2,'rm')
    else:
        text(left,302,'Waiting for the camera',INK,29)
        text(left,359,'Replay starts before push five.',SUB,21,0)
        text(left,403,'The original contact is requested first.',SUB,21,0)
    if t>=evidence['ticks']:
        caption = f"End of the test. Target error {evidence['miss_mm']:.2f} mm. Peak neighbor drift during this segment {evidence['peak_in_suffix_mm']:.2f} mm."
    elif not known:
        caption = 'Franka approaches the original contact from the archived V124 trial.'
    elif known[-1]['retreat']:
        caption = ('Franka rises before moving sideways. The next candidate must pass a fresh camera check.'
                   if known[-1]['next'] is not None else 'Franka withdraws. No checked alternative is available.')
    else:
        caption = 'The new view clears the approach. Franka descends and pushes with visual feedback.'
    d.line((40,734,1560,734),fill=EDGE,width=2)
    text(40,781,caption,color,24)
    text(40,848,'CONTROLLED REPLAY   /   Restored training state with the first approach fixed. Excluded from the 108 test layouts.',SUB,20,2)
    return canvas


def encode(root):
    dest = root.parent/'retreat-pair.mp4'
    poster = dest.with_suffix('.png')
    e = read(root/'audit.json')
    with np.load(root/'trial.npz') as f:
        z = {k:f[k] for k in ('pre_rgb','studio_ticks')}
    photos = sorted((root/'frames').glob('*.jpg'))
    if len(photos)!=e['studio_frames'] or dest.exists() or poster.exists():
        raise ValueError('Check frame count and use a fresh output path')
    cmd = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s','1600x900','-r','15','-i','-','-an','-c:v','libx264','-threads','1',
           '-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(dest)]
    ids = [int(np.searchsorted(z['studio_ticks'],f['tick'])) for f in e['checks']]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i,(t,path) in enumerate(zip(z['studio_ticks'],photos,strict=True)):
            with Image.open(path) as f:
                img = f.convert('RGB')
            if img.size!=(960,540):
                raise ValueError('Unexpected studio size')
            encoder.stdin.write(frame(img,z,e,t).tobytes())
            if i in ids:
                stop = frame(img,z,e,t,True)
                if i==ids[0]:
                    stop.save(poster)
                freeze = stop.tobytes()
                for _ in range(30):
                    encoder.stdin.write(freeze)
        last = frame(img,z,e,e['ticks'],True).tobytes()
        for _ in range(42):
            encoder.stdin.write(last)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Encoding error')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    encode(**vars(parser.parse_args()))
