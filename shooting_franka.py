"""V32 Panda implicit search and learned multiple-shooting trials."""
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('joint', 'cold', 'warm', 'pre', 'full'), studio='full',
                            runner='shooting_lab.arm', description=__doc__, model_help='V32 push model NPZ'))
