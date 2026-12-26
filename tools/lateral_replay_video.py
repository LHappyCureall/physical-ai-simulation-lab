"""Synchronize measured V96 and V46 arm states and show each planner's score."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from continual_render import FPS,HZ,MODES,digest,save
from pose_lab.geometry import CELL,HEIGHT
from lateral_lab import robot
from lateral_render import select
from tools import budget_replay_video as movie
from tools.sequence_video import font


def prepare(rows,meta):
    """Use one map covering all objects, both commands and the goal region."""
    meta['challenger'] = 'V96    Lateral MPC'
    radii = np.array([np.hypot(np.linalg.norm(a,axis=1).max()+CELL/np.sqrt(2.),HEIGHT/2.)
                      for a in meta['offsets_m']])
    points = []
    for r in rows.values():
        xy = r['state'][:,:,:2]
        points.extend(((xy-radii[None,:,None]).min((0,1)),(xy+radii[None,:,None]).max((0,1)),
                       r['actions'][:,:4].reshape(-1,2),r['goal'][None]+np.array([[-.01],[.01]])))
    for change in meta['changes']:
        points.append(np.asarray(change['original'][:4]).reshape(2,2))
    p = np.vstack(points)
    meta['map_window'] = [*((p.min(0)+p.max(0))/2),*(np.ptp(p,axis=0)+.022)]
    end = meta['full']['pushes']
    focus = [*meta['side'],*(r['push'] for r in reversed(meta['changes'])),min(3,end),end,min(2,end)]
    return sorted(list(dict.fromkeys(focus))[:2])


def heading(meta):
    if meta['unique_pass']:
        return 'A placement gained' if meta['direction']=='gain' else 'A placement lost'
    return 'Comparing the margins'


def caption(meta,t):
    a,b = meta['v46'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        if meta['unique_pass']:
            label,line = movie.explanation(meta,t)
            return label,line.replace('V60','V96')
        return 'RESULT',(f"The smaller of the two margins is {a['margin_mm']:+.2f} mm for V46 "
                         f"and {b['margin_mm']:+.2f} mm for V96. A negative value fails.")
    if t>=b['end_tick']:
        return 'FINISH','V96 has stopped. V46 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Reach the ring within 10 mm. Neither neighbor may move more than 20 mm from its start.'
    if k==2:
        return 'PUSH 2','Both arms start with the same policy. Watch the sideways offset from the start-to-goal line.'
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V96 predicted {s['forecast_peak_mm']:.2f} mm of peak drift. "
                              f"A neighbor crosses 20 mm at {b['first_breach']/HZ:.2f} s. The breach counts even if it returns.")
    fees = s['scores']
    offset = abs(s['lateral_start_mm'])
    forecast = fees['lateral_mm']
    if s['side']:
        return 'SIDE PUSH',(f'V96 tries a new side contact. The target starts {offset:.2f} mm off the line. '
                            f'V93 predicts {forecast:.2f} mm after this push.')
    if any(x['push']==k for x in meta['changes']):
        return f'PUSH {k}',('V96 chooses the solid arrow. The dashed arrow shows the lowest original cost '
                            'on the same candidate set.')
    if s['body']:
        return f'PUSH {k}','The arm aims at a neighbor. Its drift still counts from the beginning of the trial.'
    if k==5:
        return 'LAST PUSH',(f'The arm forecasts {s["forecast_mm"]:.2f} mm of target error. '
                            f'V93 estimates {forecast:.2f} mm of sideways error.')
    if k==4 and fees['tail_prob'] is not None:
        return 'PUSH 4',(f'V95 estimates a {fees["tail_prob"]:.1%} chance of rotation error above 30° '
                         'on this push. The arm accounts for that risk.')
    return f'PUSH {k}',(f'The target is {offset:.2f} mm off the line. V93 predicts {forecast:.2f} mm '
                        'of sideways error after this push.')


def offset_meter(draw,x,row,t,color):
    """Show signed lateral deviation with a common 10 mm band on both views."""
    side = row['lateral'][min(t,row['end'])]
    draw.rounded_rectangle((x+20,216,x+306,319),10,fill=movie.BG)
    movie.text(draw,x+34,241,'LATERAL',16,movie.MUTED)
    movie.text(draw,x+292,241,f'{abs(side):.2f} mm',19,color,2,'rm')
    movie.strip(draw,x+42,275,242,0,movie.EDGE,4)
    movie.strip(draw,x+133,275,60,0,'#29746b',7)
    movie.strip(draw,x+163,266,0,19,movie.INK,2)
    pos = x+163-round(3*np.clip(side,-40.,40.))
    draw.ellipse((pos-6,269,pos+6,281),fill=color)
    for a,label in [(42,'Left'),(163,'0'),(284,'Right')]:
        movie.text(draw,x+a,301,label,15,movie.MUTED,1,'mm')


def frame(rows,meta,t,photos,paused):
    end = max(r['end'] for r in rows.values())
    image = Image.new('RGB',movie.SIZE,movie.BG)
    draw = ImageDraw.Draw(image)
    movie.text(draw,36,30,'PHYSICAL AI SIMULATION LAB     /     FRANKA     /     V96',19,movie.MINT)
    movie.text(draw,34,81,heading(meta),42)
    movie.text(draw,1884,30,f'ISAAC SIM   /   {meta["split"].upper()} {meta["case"]:03d}   /   '
               f'TARGET {meta["shape_ids"][0]}   /   FRICTION {meta["friction"]:.3f}',20,movie.MUTED,2,'rm')
    movie.text(draw,654,79,'PUSHES USED',18,movie.MUTED)
    for m,y,color in [('v46',67,movie.LILAC),('full',92,movie.MINT)]:
        used = np.count_nonzero(rows[m]['ticks'][:-1]<=t)
        for j in range(5):
            movie.strip(draw,802+63*j,y,56,0,color if j<used else movie.EDGE,10)
    clock = 'Recorded-state replay   /   Paused' if paused else 'Recorded-state replay'
    movie.text(draw,1695,79,clock,24,movie.INK,1,'rm')
    movie.text(draw,1884,81,f'{t/HZ:.2f} s',30,movie.INK,2,'rm')
    movie.strip(draw,36,117,1848,0,movie.EDGE,2)
    movie.strip(draw,36,117,round(1848*t/end),0,movie.MINT,3)
    for mode,x in zip(MODES,(36,972)):
        movie.board(image,draw,x,mode,rows[mode],meta,t,end,photos[mode],layout=robot.arm_layout)
        offset_meter(draw,x,rows[mode],t,movie.LILAC if mode=='v46' else movie.MINT)
    label,line = caption(meta,t)
    size = next(v for v in (28,26,24,22) if draw.textlength(line,font(v,0))<1620)
    movie.text(draw,36,1016,label,23,movie.MINT)
    movie.strip(draw,238,999,0,36,movie.EDGE)
    movie.text(draw,264,1015,line,size,movie.INK,0)
    return image


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout)
    timeline,pauses,preview = movie.schedule(rows,meta,focus=prepare(rows,meta))
    if meta['side']:
        _,_,preview = movie.schedule(rows,meta,focus=meta['side'][:1])
    name = 'action-pair' if meta['direction']=='gain' else 'regression-pair'
    out.mkdir(parents=True,exist_ok=True)
    mp4,poster,report = [out/(name+ext) for ext in ('.mp4','.png','.json')]
    if any(p.exists() for p in (mp4,poster,report)):
        raise FileExistsError('Choose an unused comparison output')
    args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
            '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3','-pix_fmt','yuv420p',
            '-crf','16','-movflags','+faststart',str(mp4)]
    frames = 0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in timeline:
            photos = {}
            for m in MODES:
                tick = min(rows[m]['end'],t)
                with Image.open(capture/'frames'/m/f'{tick:05d}.png') as source:
                    if source.size!=(960,540):
                        raise ValueError('Unexpected scene resolution')
                    photos[m] = source.convert('RGB')
            panel = frame(rows,meta,t,photos,t in pauses)
            if t==preview:
                panel.save(poster)
            data = panel.tobytes()
            count = 1+pauses.get(t,0)+(3*FPS if t==timeline[-1] else 0)
            for _ in range(count):
                proc.stdin.write(data)
            frames += count
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Movie encoder failed')
    record.update(video=dict(geometry=movie.SIZE,frames=frames,fps=FPS,poster_tick=preview,
                             pause_extra_frames=pauses,final_extra_frames=3*FPS,
                             physics_clock='240 Hz shared, clamp each view at its own last tick',
                             miss_scale_mm=meta['scale_miss'],peak_scale_mm=meta['scale_peak']),
                  checksums={p.name:digest(p) for p in (mp4,poster)})
    save(report,record)
    print(f'{frames} frames at {FPS} fps, poster tick {preview}')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    encode(args.root,args.capture,args.out or args.root)
