"""Run a predeclared V140 physical block."""
import os
import sys
from spatial_franka import main

if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from phase_lab.robot import protocol
    block = sys.argv.pop(1)
    os.environ['PHASE_BLOCK'] = block
    modes,splits,_ = protocol(block)
    raise SystemExit(main(modes=modes,studio='full',runner='phase_lab.arm',splits=tuple(splits),
                          description=__doc__,model_help='Frozen V112 proposal weights'))
