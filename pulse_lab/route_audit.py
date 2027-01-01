"""Recreate all scene decisions without consulting the shadow outcome."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from object_lab.score import save
from pose_lab.audit import read,compare
from unified_lab.arm_score import _scan
from . import routing,robot,score


def check(root,publish=False):
    schedule = routing.schedule(root)
    paired = read(root/'scores/paired.json')['cases']
    existing = {r['full']['probe'] for b in ('gate','paired','ablate')
                for r in read(root/f'scores/{b}.json')['cases']}
    weights = read(robot.ROOT/'freeze.json')['weights']
    result = {}
    for block in ('paired','deploy'):
        modes,splits,source = robot.protocol(block)
        scenes = {}
        active = []
        for split in robot.FAMILIES:
            controller = routing.initial(root,split)
            folder = root/block/split
            meta = read(folder/'manifest.json')
            if (meta['seed']!=splits[split][0] or meta['split']!=split or meta['block']!=block
                    or meta['online']!=weights or tuple(meta['modes'])!=modes or meta['hz']!=240
                    or meta['renders']!=6 or (folder/'complete.txt').read_text().strip()!='OK'
                    or (folder/'failed.txt').exists()):
                raise ValueError('Incomplete automated controller run')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            actual = []
            for i,layout in enumerate(source(split)):
                arm = controller.select(i)
                if block=='paired':
                    r = next(r[arm] for r in paired if r['split']==split and r['case']==i)
                else:
                    r = score.trial(folder,meta,scan,layout,split,i,arm)
                    if r['probe'] in existing:
                        raise ValueError('Duplicate policy check')
                    existing.add(r['probe'])
                actual.append(f'{arm}-{i:03d}')
                controller.observe(r['success'],r['breach'])
                active.append(r)
            if controller.rows!=meta['route'] or (block=='deploy' and actual!=meta['recordings']):
                raise ValueError('Changed policy choice')
            scenes[split] = dict(start=schedule['eligibility'][split]['start'],end=controller.active,
                                 rows=controller.rows)
        result[block] = dict(scenes=scenes,metrics=score.stats(active))
        print(block,len(active),sum(r['success'] for r in active),
              [s for s,e in scenes.items() if e['start']!=e['end']])
    path = root/'scores/routes.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'deployed controllers')
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    check(**vars(cli.parse_args()))
