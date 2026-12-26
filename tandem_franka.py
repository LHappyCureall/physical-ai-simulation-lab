"""Execute a V100 paired or ablation block in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from tandem_lab.robot import protocol
    block = sys.argv.pop(1)
    os.environ['TANDEM_BLOCK'] = block
    modes,splits,_ = protocol(block)
    raise SystemExit(main(modes=modes,studio='full',runner='tandem_lab.arm',splits=tuple(splits),
                          description=__doc__,model_help='Second-push joint outcome and return model .npz for this block'))
