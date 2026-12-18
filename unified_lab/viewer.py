"""Package the V16 markerless RGB-D examples as a standalone replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_lab.geometry import CELL, COLORS, FLOOR, HEIGHT
from pose_lab.physx import HALF
from pose_lab.viewer import FPS, PAGE as BASE_PAGE

UPDATE_HZ = 5


def _example(path):
    case = dict(name=path.stem, cells=[])
    with np.load(path, allow_pickle=False) as archive:
        events, updates = archive['events'], archive['updates']
        if (events.ndim != 1 or len(events) < 2 or updates.shape != events.shape
                or not np.isin(events, (0, 1)).all() or not np.isin(updates, (0, 1)).all()):
            raise ValueError(f'Expected binary contact and update flags in {path.name}')
        t = np.arange(len(events))
        scheduled = (t > 0) & (t < len(events)-1) & (t % (FPS//UPDATE_HZ) == 0)
        if np.any(updates[~scheduled]):
            raise ValueError(f'RGB-D update outside the {UPDATE_HZ} Hz schedule in {path.name}')
        case.update(events=events.astype(int).tolist(), updates=updates.astype(int).tolist())
        for key in ('truth', 'forecast', 'optical', 'reset'):
            poses = archive[key].astype(float)
            if poses.shape != (len(events), 3, 7) or not np.isfinite(poses).all():
                raise ValueError(f'Invalid {key} poses in {path.name}')
            norm = np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
            if np.any(norm < 1.e-8):
                raise ValueError(f'Degenerate {key} quaternion in {path.name}')
            poses[..., 3:] /= norm
            case[key] = poses.round(10).tolist()
        for i in range(3):
            key = f'cells_{i}'
            xy = archive[key].astype(float)
            if (xy.ndim != 2 or xy.shape[1] != 2 or not 5 <= len(xy) <= 7
                    or not np.isfinite(xy).all() or np.max(abs(xy.mean(0))) > 1e-6):
                raise ValueError(f'Invalid centered scan {key} in {path.name}')
            grid = (xy-xy.min(0))/CELL
            if (np.max(abs(grid-grid.round())) > 1e-5
                    or len(np.unique(grid.round(), axis=0)) != len(grid)):
                raise ValueError(f'Invalid tile spacing in {key} of {path.name}')
            case['cells'].append(xy.round(10).tolist())
    return case


def build_viewer(src, out):
    cases = [_example(p) for p in sorted(Path(src).glob('*.npz'))]
    if not cases:
        raise ValueError('Expected at least one markerless RGB-D example')
    cases.sort(key=lambda case: len(case['events']))
    data = dict(cases=cases, fps=FPS, updateHz=UPDATE_HZ, cell=CELL, height=HEIGHT, floor=FLOOR, half=HALF,
                colors=COLORS.tolist())
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace('__POSE_DATA__', payload), encoding='utf8', newline='\n')
    print(f'Packaged {len(cases)} markerless RGB-D examples in {out.stat().st_size / 1e6:.2f} MB')


# Keep the V15 controls, charts, orbit camera and quaternion math unchanged.
# Explicit anchors make changes to the shared template fail at build time.
def _template(page):
    def replace(old, new):
        nonlocal page
        if old not in page:
            raise ValueError(f'Pose replay template is missing {old!r}')
        page = page.replace(old, new)

    def section(start, end, text):
        nonlocal page
        first = page.index(start)
        page = page[:first]+text+page[page.index(end, first):]

    replace('Tumbling in 3D', 'Markerless RGB-D')
    replace('docs/POSE.md', 'docs/UNIFIED.md')
    section('<div class="serial">', '<nav aria-label=', '''<div class="serial">V16 / 3D rigid body motion</div>
    <h1>Markerless <em>RGB-D</em></h1>
  </div>
  <p>One canonical scan recovers three outlines. Distinct paint identifies each piece.
     Can the model track their motion through repeated impacts? Drag either view to orbit both scenes.</p>
</div>
''')
    section('<footer>', '</footer>', '''<footer>
  <p><strong>Reading the scan.</strong> The icons show the upright shapes inferred from depth and color before motion.
  Select a piece to compare its rotations. Both views use the scanned shapes at 10 Hz on a 760 mm floor.</p>
  <p><strong>Reading the comparison.</strong> Open loop starts from the recorded state.
  RGB-D estimates poses from uniformly painted surfaces. Exact state uses simulator measurements.
  At 5 Hz both methods score each prediction before applying a correction.</p>
''')
    replace('Tagged RGB-D updates after scoring at ', 'RGB-D corrected the forecast after scoring at ')
    replace('Tagged RGB-D', 'RGB-D')
    replace('one-second boundaries.', 'scheduled 5 Hz updates.')
    replace('Exact simulator state is supplied once per second.', 'Exact simulator state is supplied at 5 Hz.')
    replace('cases,fps,cell', 'cases,fps,updateHz,cell')
    replace('j%fps===0', 'j%(fps/updateHz)===0')
    # Trails restart on the first frame *after* each successful correction.
    replace('const first=applied?applied.slice(0,frame).findLastIndex(Boolean)+1:0;',
            'let first=frame;while(first>0 && !applied?.[first-1] && first>frame-5)first--;')
    replace('for(let t=Math.max(first+1,frame-4);', 'for(let t=first+1;')
    replace('.lane{font-size:11px}', '.lane,.lane b{font-size:10px}.lane{gap:2px}')
    replace('<th>Shape</th>', '<th>Scanned shape</th>')
    replace('td .glyph{margin-right:7px}', 'td .glyph{width:27px;height:27px;margin-right:7px}')
    replace('#focus button:first-of-type{flex:1.5}', '''#focus button{flex:1 0 auto;gap:3px;padding:4px 3px}
  #focus .glyph{width:15px;height:15px}
  #detail td{font-size:12px}''')
    replace('half,cells,colors', 'half,colors')
    replace('const names=["L","T","P"];', '''const names=["Yellow target","Red","Green"];
let cells,shapes;''')
    replace('"Both "+names[focusId]+" shapes are centered to isolate rotation. "',
            'names[focusId]+" is centered in both views to isolate rotation. "')
    replace('"Showing the "+names[focusId]+" shape."', '"Showing errors for "+names[focusId].toLowerCase()+"."')

    # Derive each glyph's SVG extent from the current scan. Some are four cells wide.
    section('function glyph(i)', 'function basis(', '''function glyph(i){
  const xs=cells[i].map(v=>v[0]),ys=cells[i].map(v=>v[1]);
  const x0=Math.min(...xs),y1=Math.max(...ys);
  const w=Math.round((Math.max(...xs)-x0)/cell)+1,h=Math.round((y1-Math.min(...ys))/cell)+1;
  return '<svg class="glyph" aria-hidden="true" viewBox="-.1 -.1 '+(w+.2)+' '+(h+.2)+'">'+
    cells[i].map(([x,y])=>'<rect width="1" height="1" x="'+Math.round((x-x0)/cell)+'" y="'+
      Math.round((y1-y)/cell)+'" fill="'+paint(i)+'" stroke="#153832" stroke-width=".055"/>').join("")+"</svg>";
}
''')
    # The V15 viewer drew a white orientation dot. Keep every visible face plain.
    section('      const mark=[];', '      faces.push({normal,center,points,mark});', '')
    replace('normal,center,points,mark', 'normal,center,points')
    replace('dot:face.mark.map(vertex),', '')
    replace('points,dot:mark,i,light', 'points,i,light')
    replace('    if(mark.length)polygon(mark,"#fffce7","#132b3070",1.4);\n', '')
    replace('const shapes=cells.map(geometry);', '')
    replace('H/.148', 'H/.164')
    replace('item=cases[i];last=item.truth.length-1;', '''item=cases[i];last=item.truth.length-1;
  cells=item.cells;
  shapes=cells.map(geometry);
  names.forEach((label,n)=>{
    const button=el("focus").querySelector('[data-focus="'+n+'"]');
    button.innerHTML=glyph(n)+label;
    button.title=label+" · "+cells[n].length+" scanned tiles";
    el("scores").rows[n].cells[0].innerHTML=glyph(n)+label;
  });''')
    replace('b.innerHTML=glyph(i)+name;', 'b.textContent=name;')
    replace("'+glyph(i)+n+", "'+n+")
    return page


PAGE = _template(BASE_PAGE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build_viewer(args.src, args.out)
