"""Immutable record list for the V172 qualification, primary and ablation panels."""
from object_lab.observations import digest
from . import robot


def sources(root):
    return {p.relative_to(root).as_posix():digest(p)
            for b in (*robot.QUALIFY,*robot.BLOCKS,*robot.DEPLOY) for p in sorted((root/b).glob('*/*'))
            if p.suffix in ('.json','.npz')}
