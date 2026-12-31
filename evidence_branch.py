"""V161. Replay every eligible third push on all four V160 scenes."""
from spatial_franka import main
from evidence_lab.branches import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='evidence_lab.branches',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
