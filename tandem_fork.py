"""V100. Restore the post-probe pose on held-out layouts and intervene once."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('factual','alternative'),runner='tandem_lab.fork',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V100 model for both continuations'))
