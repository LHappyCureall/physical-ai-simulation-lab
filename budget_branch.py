"""V57 physical interventions at settled V56 failure states."""
import os
from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('factual','alternative'),studio='alternative',
                          runner='budget_lab.branch_arm',description=__doc__,
                          model_help='Frozen V56 controller weights'))
