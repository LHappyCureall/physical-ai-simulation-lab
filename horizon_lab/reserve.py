"""Score a post-diagnosis paired study, outside the frozen V40 population."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import score
from .robot import protocol


def audit(root, publish=False):
    root = Path(root)
    dst = root/'scores/reserve.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    # Check that the follow-up uses neither demonstration nor primary layouts.
    seen = set()
    for block in ('paired', 'holdout', 'reserve'):
        for split in ('low', 'high'):
            for initial, goal, _ in protocol(block)[2](split):
                key = tuple(initial[:, :2].ravel())+tuple(goal)
                if key in seen:
                    raise ValueError('A layout appeared in multiple studies')
                seen.add(key)
    if len(seen) != 120:
        raise ValueError('Missing study layouts')
    data = score.evaluate_both(root, 'reserve')
    data['sources'] = {p.relative_to(root).as_posix(): digest(p)
                       for p in sorted((root/'reserve').glob('*/*'))
                       if p.suffix in ('.json', '.npz')}
    if publish:
        save(dst, data)
    else:
        compare(data, read(dst), 'reserve')
    return data['paired']['full_vs_reserve']


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    print(audit(args.root, args.publish))
