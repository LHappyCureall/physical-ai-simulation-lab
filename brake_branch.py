"""V143 historical physical interventions on the second push."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('center','short','brake'),runner='brake_lab.branches',
                          description=__doc__,splits=('low','high','west','east')))
