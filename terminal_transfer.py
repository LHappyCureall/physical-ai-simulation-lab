"""Repeat held-out resets 046–053 with only the assigned target friction exchanged."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('v46','full'),studio='full',runner='terminal_lab.transfer',
                          description=__doc__,model_help='Frozen V55 response model'))
