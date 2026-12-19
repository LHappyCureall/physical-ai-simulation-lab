"""V34 Panda fast shooting and shortlist verification."""
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('fast', 'fixed', 'adaptive', 'full'), studio='full',
                            runner='fidelity_lab.arm', description=__doc__, model_help='V33 verifier model NPZ'))
