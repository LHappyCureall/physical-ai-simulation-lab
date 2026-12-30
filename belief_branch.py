"""V152. Fork an unmodified verified V148 shortlist after exact replay of the physical probe."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='belief_lab.forks',splits=('low','high','west','east'),
                          description=__doc__,model_help='V112 checkpoint'))
