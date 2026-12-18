"""V26 confirmation with shorter stroke and stop options."""
from spatial_franka import main as launch


if __name__=='__main__':
    raise SystemExit(launch(modes=('v24','risk','guard'),studio='guard',runner='implicit_lab.guard_arm',
                            description=__doc__,model_help='V23 checkpoint NPZ'))
