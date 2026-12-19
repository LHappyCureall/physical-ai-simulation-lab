"""V28 RGB-D joint-driven Panda planning with batched implicit contact rollouts."""
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('risk', 'guard', 'target', 'joint'), studio='joint',
                            runner='coupled_lab.arm', description=__doc__, model_help='V27 residual NPZ'))
