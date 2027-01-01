"""V172. Replay every eligible third push on all four V168 scenes."""
from spatial_franka import main
from pulse_lab.branches import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='pulse_lab.branches',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
