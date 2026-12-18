"""Execute V26 closed-loop Franka trials with scenario-based MPC."""
from spatial_franka import main as launch


def main():
    return launch(modes=('v22', 'v24', 'expected', 'risk'), studio='risk',
                  runner='implicit_lab.arm', description=__doc__, model_help='Archived V23 residual checkpoint NPZ')


if __name__ == '__main__':
    raise SystemExit(main())
