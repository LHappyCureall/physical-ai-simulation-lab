"""V30 Panda CPU, GPU and gradient-refined planning trials."""
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('cpu', 'target', 'gpu', 'adjoint'), studio='adjoint',
                            runner='adjoint_lab.arm', description=__doc__, model_help='V29 residual NPZ'))
