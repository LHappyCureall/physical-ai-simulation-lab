"""New paired continuations from the V60 development failures."""
from budget_lab import robot,branch as previous
from budget_lab.branch import MODES,advance,history,intervene,read


DESIGN = {'low':((2,4),(8,4),(13,4),(4,5)),
          'high':((7,5),(9,4),(19,4),(17,5)),
          'west':((0,3),(6,3),(11,4),(13,4)),
          'east':((1,4),(11,4),(12,3),(21,3))}


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def schedule(split):
    return previous.schedule(split,design=DESIGN,lookup=source,bench=robot,version='V63')


def run(args):
    from budget_lab import branch_arm,planner
    from . import branch
    branch_arm.run(args,branch=branch,robot=robot,planner=planner,label='V63',origin='V60')
