"""Execute V24 closed-loop Franka trials with recursive model reranking."""
from spatial_franka import main as launch


def main():
    return launch(modes=('v22', 'single', 'multi', 'residual'), studio='residual',
                  runner='recursive_lab.arm', description=__doc__, model_help='Residual checkpoint NPZ')


if __name__ == '__main__':
    raise SystemExit(main())
