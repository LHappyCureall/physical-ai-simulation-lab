"""Collect a complete V55 exploration round or its frozen validation block."""
import os
import sys

from spatial_franka import main


if __name__ == '__main__':
    if len(sys.argv)<2 or sys.argv[1] not in ('round1','round2','validation'):
        raise SystemExit('Usage: terminal_explore.py {round1,round2,validation} --out ... --split ... --model ...')
    block = sys.argv.pop(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['TERMINAL_EXPLORATION'] = block
    mode = 'test' if block=='validation' else 'explore'
    raise SystemExit(main(modes=(mode,),studio=mode,runner='terminal_lab.explore_arm',
                          description=__doc__,model_help='Unmodified V46 policy checkpoint'))
