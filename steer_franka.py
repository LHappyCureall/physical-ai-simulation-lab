"""Collect the V44 paired component pilot in Isaac Sim."""
import os
import sys

from spatial_franka import main

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'pilot'
    os.environ['STEER_BLOCK'] = block
    from steer_lab.robot import protocol
    raise SystemExit(main(modes=protocol(block)[0], studio='full', runner='steer_lab.arm',
                          description=__doc__, model_help='V43 recoverability weights'))
