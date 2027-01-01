"""V170. Rerun V168 push two with equal image budgets and fresh cameras."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='pulse_lab.clock_pair',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='V112 checkpoint'))
