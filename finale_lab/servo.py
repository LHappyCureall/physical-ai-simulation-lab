"""V120. Add a fast release check on strokes with high transient tilt risk."""
from reserve_lab.servo import Guard,frequency,select as previous


def select(mode,index,plan):
    if mode in ('v46','v116'):
        return previous('v46' if mode=='v46' else 'full',index,plan)
    policy = previous('full',index,plan)
    if policy is not None and index and plan['commands'] and mode!='notip':
        h = plan['horizon']
        winner = h['finalists'][h['selected']]
        if winner['finish120']['tip']>=.15:
            return Guard(True,bool(winner['body']))
    return policy
