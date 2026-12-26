"""Reproduce the East 010 second-push decision poster from measured poses and costs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from continual_render import digest,save
from pose_lab.geometry import CELL
from tandem_lab import robot
from tandem_render import annotate,pair,ranking


def evidence(root):
    rows,meta = pair(root,'east',10)
    annotate(root,rows,meta)
    r = rows['full']
    plan = r['log']['plans'][1]
    ranking(plan)
    h = plan['horizon']
    a,j = h['lateral']['prior'],h['selected']
    pool = h['finalists']
    feasible = [k for k,f in enumerate(pool) if f['feasible']]
    if (a,j,h['tandem']['prior'],pool[a]['body'],pool[j]['body'])!=(0,2,0,0,1):
        raise ValueError('Expected a target-to-neighbor switch on East 010')
    scores = []
    for k in feasible:
        f = pool[k]
        prior = h['lateral']['rows'][k]
        fees = h['tandem']['rows'][k]
        terms = dict(base=f['base_cost_m'],spin=prior['world_m'],joint=fees['joint_m'],
                     value=fees['value_m'],geometry=fees['geometry_m'],reserve=fees['spill_m'])
        np.testing.assert_allclose(sum(terms.values()),f['cost_m'],rtol=0.,atol=1.e-10)
        scores.append(dict(index=k,number=k+1,body=f['body'],first=f['commands'][0],
                           cost_mm={name:float(1000.*v) for name,v in terms.items()},
                           total_mm=1000.*f['cost_m']))
    def winner(drop):
        return min(scores,key=lambda s:s['total_mm']-sum(s['cost_mm'][k] for k in drop))['index']
    before,after = [next(s for s in scores if s['index']==k) for k in (a,j)]
    drift_removed = winner(['reserve'])
    if winner([])!=j or drift_removed!=a:
        raise ValueError('The reserve did not change the winner')
    tick,end = r['ticks'][1:3]
    moved = meta['full']['stages'][1]
    if not moved['moved_neighbor'] or moved['body']!=1:
        raise ValueError('No measured red-neighbor motion')
    return dict(selection=meta,trial='East 010',push=2,tick=int(tick),end_tick=int(end),
                pose=r['state'][tick,:,:7].tolist(),goal=r['goal'].tolist(),
                red_after=r['state'][end,1,:2].tolist(),movement_mm=moved['settled_motion_mm'][1],
                total_candidates=len(pool),feasible=scores,original_index=a,selected_index=j,
                original_number=a+1,selected_number=j+1,without_reserve_index=drift_removed,
                without_learned_terms_index=winner(['joint','value']),
                gap_mm=before['total_mm']-after['total_mm'])


def polygons(poses,tiles):
    box = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*CELL/2.
    for pose,offset in zip(poses,tiles,strict=True):
        centers = np.asarray(offset)
        xy = centers[:,None,:]+box
        xyz = np.pad(xy.reshape(-1,2),((0,0),(0,1)))
        actual = Rotation.from_quat(pose[3:7]).apply(xyz)+pose[:3]
        yield 1000.*actual[:,:2].reshape(-1,4,2)


def draw(m,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Polygon
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as path

    bg,panel,edge = '#081624','#102437','#30465a'
    ink,muted,mint,gold,rose = '#f1f6fc','#afc4d6','#56efd0','#ffc481','#ff9583'
    fig = plt.figure(figsize=(16,9),facecolor=bg)
    def text(x,y,label,size,color=ink,bold=False,right=False,mono=False):
        fig.text(x,y,label,fontsize=size,va='center',ha='right' if right else 'left',
                 color=color,weight='bold' if bold else 'normal',
                 family='DejaVu Sans Mono' if mono else 'DejaVu Sans')
    def rule(a,b,y):
        fig.add_artist(Line2D([a,b],[y,y],transform=fig.transFigure,color=edge,lw=1))
    text(.036,.948,'PHYSICAL AI SIMULATION LAB    /    FRANKA    /    V100',11,mint,True)
    text(.963,.948,'ISAAC SIM    /    EAST 010    /    PUSH 2',11,muted,True,True,True)
    text(.034,.875,'Why Franka moved the red neighbor',30,ink,True)
    text(.962,.878,f"#{m['original_number']}   →   #{m['selected_number']}",26,mint,True,True)
    rule(.035,.965,.815)

    text(.035,.770,'Measured layout before contact',15,ink,True)
    text(.487,.770,f"Tick {m['tick']}   /   240 Hz",10.5,muted,False,True,True)
    ax = fig.add_axes([.035,.265,.452,.466],facecolor=panel)
    ax.set_xlim(298,740)
    ax.set_ylim(-136,120)
    ax.set_aspect('equal',adjustable='box')
    ax.set_xticks(np.arange(340,721,20))
    ax.set_yticks(np.arange(-120,121,20))
    ax.tick_params(length=0,labelbottom=False,labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color='#20384b',lw=.6)
    ax.set_axisbelow(True)
    outline = [path.Stroke(linewidth=5,foreground=bg),path.Normal()]
    for cells,col in zip(polygons(m['pose'],m['selection']['offsets_m']),
                         ('#e5b536','#e85a43','#32a97b'),strict=True):
        for tile in cells:
            ax.add_patch(Polygon(tile,fc=col,ec='#162c3b',lw=.45))
    goal = np.array(m['goal'])*1000.
    ax.add_patch(Circle(goal,10.,ec=ink,fc='none',lw=1.8,zorder=8))
    ax.scatter(*goal,c=ink,s=10,zorder=8)
    ax.annotate('Goal',xy=goal+[9.,-5.],xytext=goal+[38.,-24.],color=ink,fontsize=11,
                arrowprops=dict(arrowstyle='-',color=muted,lw=1.),zorder=9)
    xy = np.array(m['pose'])[1,:2]*1000.
    after_xy = np.array(m['red_after'])*1000.
    ax.annotate('',xy=after_xy,xytext=xy,arrowprops=dict(arrowstyle='-|>',lw=2.2,color=ink,
                shrinkA=0,shrinkB=0,mutation_scale=13),zorder=9)
    ax.annotate(f"Red moved {m['movement_mm']:.2f} mm",xy=after_xy,xytext=[342.,81.],fontsize=11,
                va='center',color=ink,arrowprops=dict(arrowstyle='-',color=ink,lw=1.,shrinkB=4),
                bbox=dict(boxstyle='round,pad=.25',fc=panel,ec='none'),zorder=9)
    refs = [next(z for z in m['feasible'] if z['index']==k) for k in (m['original_index'],m['selected_index'])]
    for s,col,fmt,dx in zip(refs,(gold,mint),('--','-'),(-27,26),strict=True):
        start,end = 1000.*np.array(s['first'][:4]).reshape(2,2)
        patch = ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',linestyle=fmt,
                  color=col,lw=2.6,mutation_scale=16,shrinkA=0,shrinkB=0),zorder=8)
        patch.arrow_patch.set_path_effects(outline)
        ax.scatter(*start,s=45,c=col,edgecolor=bg,zorder=9)
        ax.text(start[0]+dx,start[1],f"#{s['number']}",color=col,va='center',ha='center',
                weight='bold',fontsize=13,zorder=9)
    ax.plot([338,388],[-108,-108],color=muted,lw=2)
    ax.text(338,-97,'50 mm',color=muted,fontsize=10)
    text(.036,.232,'#1   Original stroke',11,gold,True)
    text(.242,.232,'#3   Executed stroke',11,mint,True)

    text(.525,.770,'How the scores changed',15,ink,True)
    text(.964,.770,'Lower wins  /  mm',10.5,muted,False,True,True)
    text(.525,.706,'COST TERM',10,muted,True)
    text(.819,.706,'#1   Target',12,gold,True,True)
    text(.963,.706,'#3   Neighbor',12,mint,True,True)
    rule(.525,.964,.679)
    lines = [('base','Base planner'),('spin','Rotation'),('joint','Learned placement'),
             ('value','Execution return'),('geometry','Goal geometry'),('reserve','Drift reserve')]
    for j,(key,label) in enumerate(lines):
        y = .648-j*.049
        text(.525,y,label,12,mint if key=='reserve' else ink,key=='reserve')
        for x,s in zip((.819,.963),refs,strict=True):
            val = s['cost_mm'][key]
            text(x,y,f'{val:.3f}' if j==0 else f'{val:+.3f}',12,mint if key=='reserve' else ink,
                 key=='reserve',True,True)
    rule(.525,.964,.365)
    text(.525,.326,'Total cost',13,ink,True)
    for x,s,col in zip((.819,.963),refs,(gold,mint),strict=True):
        text(x,.326,f"{s['total_mm']:.3f}",15,col,True,True,True)
    text(.525,.269,f"#3 wins by {m['gap_mm']:.3f} mm with the drift reserve included.",11.5,ink,True)
    text(.525,.231,'Removing only this term restores #1 on the same shortlist.',11,muted)
    rule(.035,.964,.191)

    text(.035,.148,'SEPARATE EXECUTIONS',10.5,mint,True)
    text(.035,.102,'Both miss the goal',16,ink,True)
    text(.035,.057,'Only V100 keeps drift within 20 mm.',11,muted)
    for x,label in [(.626,'FINAL ERROR   /   10 mm'),(.963,'PEAK DRIFT   /   20 mm')]:
        text(x,.148,label,10.5,muted,True,True)
    for y,k,label in [(.101,'v46','V46'),(.054,'full','V100')]:
        r = m['selection'][k]
        text(.402,y,label,12,ink,True)
        for x,key,limit in [(.626,'final_mm',10.),(.963,'peak_mm',20.)]:
            text(x,y,f"{r[key]:.2f} mm",13,mint if r[key]<=limit else rose,True,True,True)
    fig.savefig(out,dpi=144,facecolor=bg)
    plt.close(fig)


def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    png,record = (out/f'second-push.{ext}' for ext in ('png','json'))
    if png.exists() or record.exists():
        raise FileExistsError('Choose a new decision poster directory')
    m = evidence(root)
    draw(m,png)
    save(record,dict(**m,checksums={png.name:digest(png)}))
    print('Decision gap',m['gap_mm'],'mm')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    main(args.root,args.out or args.root)
