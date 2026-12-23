"""V79. Verify model identities and replay the RGB-D decisions and sampler."""
from argparse import ArgumentParser
from pathlib import Path

from budget_lab.acquisition import audit as replay
from object_lab.observations import digest
from pose_lab.audit import read
from . import robot


def verify_models(root,block):
    artifacts = dict(drive_sha256=robot.DRIVE,world_sha256=robot.WORLD,library_sha256=robot.LIBRARY,
                     seed_sha256=robot.SEED)
    expected = {k:digest(path) for k,path in artifacts.items()}
    for split in robot.protocol(block)[1]:
        record = read(root/block/split/'manifest.json')
        if any(record[k]!=v for k,v in expected.items()):
            raise ValueError('Changed dynamics model or candidate library')


def audit(root,publish=False):
    from . import planner
    for block in (*robot.ADAPT,*robot.QUALIFY):
        verify_models(root,block)
    return replay(root,publish,robot=robot,planner=planner,label='V79')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
