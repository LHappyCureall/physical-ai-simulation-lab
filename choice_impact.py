"""Repeat each changed third action both with and without the learned return."""
from spatial_franka import main
from choice_lab.robot import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('full','norl'),runner='choice_lab.impact',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
