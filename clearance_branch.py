"""V63 physical interventions at settled V60 failure states."""
import os
from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('factual','alternative'),studio='alternative',
                          runner='clearance_lab.branch',splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V60 controller weights'))
