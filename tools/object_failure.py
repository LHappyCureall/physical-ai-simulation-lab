"""Compare recorded decision frames in the largest paired regression."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __package__:
    from .pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _label, _line
else:
    from pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _label, _line


def build(root):
    scores = json.loads((root/'scores/robot.json').read_text())
    case = max(scores['cases'],key=lambda c:c['risk']['final_mm']-c['active']['final_mm'])
    i = case['case']
    fig = plt.figure(figsize=(14,7.6),facecolor=PAPER)
    _label(fig,.036,.936,'When a lower predicted risk led to a larger miss',21,bold=True)
    _label(fig,.963,.936,f'FRANKA    /    LAYOUT {i:02d}',12,RUST,True,'right')
    _line(fig,.036,.887,.963)
    for row,(key,label,color) in enumerate([('active','Active probe',PURPLE),('risk','Risk-aware',GREEN)]):
        with np.load(root/f'robot/{key}-{i:03d}.npz') as z:
            p = z['K'] @ (z['T'][:3,:3].T @ (np.r_[z['goal'],.10]-z['T'][:3,3]))
            x,y = p[:2]/p[2]
            frames = z['rgb']
        top = .835-row*.39
        _label(fig,.036,top,label,15,color,True)
        _label(fig,.963,top,'Distance to goal   /   mm',11,SOFT,False,'right')
        for k,frame in enumerate(frames):
            left = .036+.235*k
            ax = fig.add_axes([left,top-.288,.222,.251])
            ax.imshow(frame)
            ax.set(xlim=(7.5,467.5),ylim=(320.5,38.5))
            for c,size,lw in [(INK,15,4),('white',12,2)]:
                ax.plot(x,y,marker='+',ms=size,mew=lw,mec=c)
            ax.axis('off')
            _label(fig,left,top-.319,'Start' if k==0 else f'Push {k}',11.5,bold=True)
            _label(fig,left+.222,top-.319,f"{case[key]['distance_mm'][k]:.2f}",12.5,color,True,'right')
    _line(fig,.036,.075,.963)
    _label(fig,.036,.038,'Original overhead RGB frames at each decision. The cross marks the goal.',11,SOFT)
    fig.savefig(root/'failure.png',dpi=115)
    plt.close(fig)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    build(cli.parse_args().root)
