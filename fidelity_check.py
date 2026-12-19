"""Compare V34 six-queue and expanded verification on fresh Panda layouts."""
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('full', 'wide'), studio='full', runner='fidelity_lab.followup',
                            description=__doc__, model_help='V33 verifier model NPZ'))
