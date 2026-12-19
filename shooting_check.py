"""Run the independent V32 drift-penalty follow-up on the simulated Panda."""
import argparse
import os

from spatial_franka import main as launch


if __name__ == '__main__':
    # Reject a missing or invalid split before starting Isaac Sim.
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--split', choices=('low', 'high'), required=True)
    import sys
    if not any(flag in sys.argv for flag in ('--help', '-h')):
        options.parse_known_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(launch(modes=('joint', 'full', 'guard'), studio='guard',
                            runner='shooting_lab.check_arm', description=__doc__,
                            model_help='Frozen V32 push model NPZ'))
