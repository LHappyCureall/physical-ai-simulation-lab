"""V174. Replay every eligible third push on all four V172 scenes."""
from spatial_franka import main
from regain_lab.branches import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='regain_lab.branches',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
