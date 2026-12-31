"""V157. Replay every eligible third push on all four V156 scenes."""
from spatial_franka import main
from choice_lab.branches import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='choice_lab.branches',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
