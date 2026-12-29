"""V133 historical physical interventions on the third push."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('center','right','left'),runner='pivot_lab.branches',
                          description=__doc__,splits=('low','high','west','east')))
