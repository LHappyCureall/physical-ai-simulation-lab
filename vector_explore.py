"""V101. Explore alternate object contacts at the first post-probe decision."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('factual','alternative'),runner='vector_lab.explore',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V100 model for both continuations'))
