"""Paired Franka pushes with a 52 degree rotation of the original task geometry."""
import os

from spatial_franka import main as launch


def run(args):
    from reach_lab.arm import run as capture
    capture(args, confirm='lateral')


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('v34', 'reach', 'full'), studio='full', runner='reach_lateral',
                            description=__doc__, model_help='V36 critic checkpoint NPZ'))
