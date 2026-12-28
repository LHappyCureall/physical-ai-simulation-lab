"""Execute a V108 paired or ablation block in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from anchor_lab.robot import protocol
    block = sys.argv.pop(1)
    os.environ['ANCHOR_BLOCK'] = block
    modes,splits,_ = protocol(block)
    raise SystemExit(main(modes=modes,studio='full',runner='anchor_lab.arm',splits=tuple(splits),
                          description=__doc__,model_help='Execution-trained contact generator .npz for this block'))
