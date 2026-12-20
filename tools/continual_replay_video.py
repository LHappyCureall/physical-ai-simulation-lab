"""Compose a synchronized V46/V52 recorded-state replay and verify its source clocks."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from continual_render import FPS, HZ, MODES, camera_digest, digest, samples, save, select
from pose_lab.geometry import CELL
from spatial_lab.robot import arm_layout
from tools.sequence_video import font


SIZE = (1920,1080)
BG, PANEL, INK, MUTED = '#09131e','#112332','#f3f6fa','#aec3d2'
EDGE, MINT, LILAC, RED = '#2c4353','#62f0d0','#bdc8ff','#ff8c78'
YELLOW = '#ffdb48'
KINDS = ('Approach','Lower','Advance','Lift','Return','Settle')
S = 3
MAP = (327,242)


def text(draw,x,y,label,size=22,color=INK,style=1,anchor='lm'):
    draw.text((x,y),label,fill=color,font=font(size,style),anchor=anchor)


def strip(draw,x,y,dx,dy,color,width=2):
    draw.line((x,y,x+dx,y+dy),fill=color,width=width)


@lru_cache(maxsize=2)
def tiles(split):
    corners = np.array([[-1.,-1.],[-1.,1.],[1.,1.],[1.,-1.]])*CELL/2.
    return tuple(np.concatenate([p[:,None,:]+corners,np.zeros((len(p),4,1))],axis=2)
                 for p in arm_layout(split))


def plan_map(row,split,t,k,done,change):
    """Measured state in an orthographic XY view. Arrows show proposed commands."""
    w,h = MAP
    view = Image.new('RGB',(S*w,S*h),'#132838')
    d = ImageDraw.Draw(view)
    scale = min(w/.397,h/.316)*S
    center = np.array([.516,0.])
    def point(p):
        return (np.asarray(p)[...,:2]-center)*[scale,-scale]+[w*S/2,h*S/2]
    def ring(p,r,color,width=2,fill=None):
        x,y = point(p)
        d.ellipse((x-r,y-r,x+r,y+r),outline=color,width=width*S,fill=fill)
    def arrow(u,ghost=False):
        a,b = point(u[:2]),point(u[2:4])
        direction = b-a
        length = np.linalg.norm(direction)
        direction /= length
        sides = np.array([direction[1],-direction[0]])*S*5.
        tail = b-direction*S*10.
        color = '#aec2d3' if ghost else '#f6ffff'
        if ghost:
            for distance in np.arange(0.,length-10*S,S*8.):
                d.line([tuple(a+distance*direction),tuple(a+(distance+4*S)*direction)],fill=color,width=S*2)
        else:
            d.line([tuple(a),tuple(tail)],fill='#0a1522',width=S*6)
            d.line([tuple(a),tuple(tail)],fill=color,width=S*3)
        d.polygon([tuple(b),tuple(tail+sides),tuple(tail-sides)],fill=color)
    for l in np.arange(-.2,.201,.05):
        x,y = point(center+l)
        d.line((x,0,x,h*S),fill='#203848',width=S)
        d.line((0,y,w*S,y),fill='#203848',width=S)
    state = row['state']
    for i in (0,1,2):
        pose = state[t,i]
        cells = tiles(split)[i]
        xy = Rotation.from_quat(pose[3:7]).apply(cells.reshape(-1,3))+pose[:3]
        for vertices in point(xy).reshape(-1,4,2):
            d.polygon(list(map(tuple,vertices)),fill=('#af942e','#c55442','#39875c')[i])
    trail = point(state[:t+1:2,0])
    if len(trail)>1:
        d.line(list(map(tuple,trail)),fill=YELLOW,width=S*3)
    for j in (1,2):
        ring(state[0,j],scale*.020,MUTED,width=1)
        ring(state[t,j],S*4,INK,width=1,fill='#182330')
    ring(row['goal'],scale*.010,INK,width=2)
    ring(state[t,0],S*4,'#17222f',width=1,fill=YELLOW)
    if not done:
        if change:
            arrow(change['original'],True)
        arrow(row['actions'][k])
    return view.resize(MAP,Image.Resampling.LANCZOS)


def trace(d,x,y,t,end,values,name,limit,maximum,color,done):
    value = values[t]
    over = value>limit and (done or limit==20)
    tone = RED if over else MINT if value<=limit else INK
    text(d,x,y,name,22)
    text(d,x+183,y,f'{limit} mm limit',19,MUTED,0)
    text(d,x+545,y,f'{value:.2f} mm',31,tone,2,'rm')
    w,h = 545,61
    base = y+83
    line = base-h*limit/maximum
    strip(d,x,base,w,0,EDGE,1)
    for at in range(0,w-4,10):
        strip(d,x+at,line,5,0,'#7291a6',2)
    stamps = np.arange(t+1)
    curve = np.stack([x+w*stamps/end,base-h*values[stamps]/maximum],axis=1)
    if t:
        d.line(list(map(tuple,curve)),fill=color,width=4,joint='curve')
    a,b = curve[-1]
    d.ellipse((a-6,b-6,a+6,b+6),fill=tone)


def board(canvas,d,x,m,r,meta,t,end,photo):
    color = MINT if m=='full' else LILAC
    t = min(t,r['end'])
    done = t == r['end']
    k = min(len(r['actions'])-1,np.searchsorted(r['ticks'],t,side='right')-1)
    change = next((a for a in meta['changes'] if a['push']==k+1 and m=='full'),None)
    title = 'V52    Learned ranking' if m=='full' else 'V46    Baseline'
    strip(d,x,138,0,34,color,6)
    text(d,x+20,154,title,32,color)
    if done:
        message = 'Both limits met' if meta[m]['success'] else 'Drift limit exceeded'
        text(d,x+912,154,message,26,MINT if meta[m]['success'] else RED,1,'rm')
    else:
        phase = KINDS[r['phase'][t]]
        prefix = 'New command   /   ' if change else ''
        text(d,x+912,154,f'{prefix}Push {k+1} of {len(r["actions"])}   ·   {phase}',
             23,color if change else INK,1,'rm')
    canvas.paste(photo.resize((912,513),Image.Resampling.LANCZOS),(x,193))
    d.rectangle((x,719,x+911,960),fill=PANEL)
    canvas.paste(plan_map(r,meta['split'],t,k,done,change),(x,719))
    trace(d,x+347,749,t,end,r['miss'],'Target error',10,160.,color,done)
    strip(d,x+347,839,545,0,EDGE,1)
    trace(d,x+347,868,t,end,r['peak'],'Peak drift',20,26.,color,done)


def explanation(meta,t):
    if t>=meta['full']['end_tick']:
        gain = meta['v46']['peak_mm']-meta['full']['peak_mm']
        return 'RESULT',f'Both reach the goal. V52 reduces peak neighbor drift by {gain:.2f} mm in this layout.'
    if t>=meta['v46']['end_tick']:
        return 'LAST PUSH','V46 has stopped. V52 makes one final adjustment to reach the goal.'
    if t>=meta['first_breach']:
        return 'DRIFT LIMIT','A neighbor crosses the 20 mm limit on the third V46 push.'
    for j,change in reversed(list(enumerate(meta['changes']))):
        if t>=change['tick']:
            if not j:
                a,b = [1000*np.linalg.norm(np.subtract(change[k][2:4],change[k][:2]))
                       for k in ('original','executed')]
                return 'PUSH 2',f'V52 shortens its planned stroke from {a:.0f} to {b:.0f} mm. The dashed arrow shows its original plan.'
            return 'PUSH 3','V52 switches sides. The white arrow shows its new command and the dashed arrow its original plan.'
    return 'TASK','Place the yellow center within 10 mm of the goal. Keep each neighbor within 20 mm of its start.'


def frame(rows,meta,t,photos,hold=False):
    end = max(r['end'] for r in rows.values())
    img = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(img)
    text(d,36,30,'PHYSICAL AI SIMULATION LAB     /     FRANKA',19,MINT)
    text(d,34,81,'Same goal, different pushes',42)
    text(d,1884,30,f'ISAAC SIM     /     {meta["split"].upper()} FRICTION     /     PAIR {meta["case"]:03d}',
         20,MUTED,2,'rm')
    clock = 'Recorded-state replay   /   Paused' if hold else 'Recorded-state replay'
    text(d,1695,79,clock,24,INK,1,'rm')
    text(d,1884,81,f'{t/HZ:.2f} s',30,INK,2,'rm')
    strip(d,36,117,1848,0,EDGE,2)
    strip(d,36,117,round(1848*t/end),0,MINT,3)
    for m,x in zip(MODES,(36,972)):
        board(img,d,x,m,rows[m],meta,t,end,photos[m])
    label,detail = explanation(meta,t)
    text(d,36,1016,label,23,MINT)
    strip(d,238,999,0,36,EDGE)
    text(d,264,1015,detail,28,INK,0)
    return img


def schedule(rows,meta):
    """One shared physics clock. Pause both views during the two changed commands."""
    stop = max(row['end'] for row in rows.values())
    timeline = [*range(0,stop,HZ//FPS),stop]
    pauses = {}
    for event in meta['changes']:
        lo = event['tick']
        contact = lo+np.flatnonzero(rows['full']['phase'][lo:]==2)[0]
        pauses[timeline[np.searchsorted(timeline,contact)]] = int(1.5*FPS)
    return timeline,pauses


def verify_data(root,capture):
    rows,meta = select(root)
    record = json.loads((capture/'capture.json').read_text(encoding='utf8'))
    if record['selection']!=meta or record['physics_steps']!=0:
        raise ValueError('Wrong source recordings or clock')
    for m,r in rows.items():
        stream = record['capture'][m]
        if (stream['ticks'] != samples(r) or stream['max_tcp_error_mm']>.1
                or stream['sha256'] != camera_digest(capture/'frames'/m,samples(r))):
            raise ValueError('Unexpected sample sequence or TCP difference')
    # Captions are specific to this pair. Refuse to reuse them on a different outcome.
    if ((meta['split'],meta['case'])!=('low',18)
            or [c['push'] for c in meta['changes']] != [2,3]
            or rows['v46']['miss'][-1]>10 or rows['v46']['peak'][-1]<=20):
        raise ValueError('Captions require a new review')
    meta['first_breach'] = int(np.flatnonzero(rows['v46']['peak']>20.)[0])
    return rows,meta,record


def encode(root,capture,dest):
    rows,meta,record = verify_data(root,capture)
    timeline,pauses = schedule(rows,meta)
    dest.mkdir(parents=True,exist_ok=True)
    mp4 = dest/'action-pair.mp4'
    poster = dest/'action-pair.png'
    report = dest/'action-pair.json'
    if any(p.exists() for p in (mp4,poster,report)):
        raise FileExistsError('Select an empty output location')
    args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1920x1080','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3',
            '-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(mp4)]
    # Preview midway through the third push, just before the V46 drift limit is breached.
    preview = timeline[np.searchsorted(timeline,meta['first_breach']-40)]
    frames = 0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in timeline:
            photos = {}
            for m in MODES:
                tick = min(rows[m]['end'],t)
                with Image.open(capture/'frames'/m/f'{tick:05d}.png') as source:
                    if source.size != (960,540):
                        raise ValueError('Unexpected scene resolution')
                    photos[m] = source.convert('RGB')
            panel = frame(rows,meta,t,photos,hold=t in pauses)
            if t == preview:
                panel.save(poster)
            data = panel.tobytes()
            count = 1+pauses.get(t,0)+(3*FPS if t==timeline[-1] else 0)
            for _ in range(count):
                proc.stdin.write(data)
            frames += count
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    record.update(video=dict(geometry=SIZE,frames=frames,fps=FPS,poster_tick=preview,
                             pause_extra_frames=pauses,final_extra_frames=3*FPS,
                             physics_clock='240 Hz shared, clamp each view at its own last tick',
                             first_v46_breach_tick=meta['first_breach']),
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
