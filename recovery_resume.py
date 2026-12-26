"""Replan with fresh RGB-D after an accepted retry at a V88 planner stop."""
from spatial_franka import main

if __name__ == '__main__':
    raise SystemExit(main(modes=('resume',),runner='recovery_lab.resume',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V88 return checkpoint'))
