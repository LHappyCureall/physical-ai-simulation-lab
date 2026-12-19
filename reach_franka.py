"""Run V35–V36 joint-driven Franka experiments. Use --confirm for the replication."""
import os
import sys

from spatial_franka import main as launch


def run(args):
    """Confirmation entry point imported by the launcher after Kit initialization."""
    from reach_lab.arm import run as capture
    capture(args, confirm=True)


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    confirm = '--confirm' in sys.argv[1:]
    if confirm:
        sys.argv.remove('--confirm')
    modes = ('v34', 'full') if confirm else ('v34', 'reach', 'value', 'full')
    raise SystemExit(launch(modes=modes, studio='full', runner='reach_franka' if confirm else 'reach_lab.arm',
                            description=__doc__, model_help='V36 value and risk checkpoint NPZ'))
