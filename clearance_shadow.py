"""Execute the rejected V63 round-two network on the reserved V64 ablation layouts."""
import os

from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from clearance_lab.score_protocol import FAMILIES
    raise SystemExit(main(modes=('full',), studio='full', runner='clearance_lab.shadow',
                          splits=FAMILIES, description=__doc__,
                          model_help='Rejected V63 round-two candidate.npz'))
