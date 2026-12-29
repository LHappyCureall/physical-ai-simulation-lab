"""V140 promotion is fail closed. V136 is the experimental comparator."""
from math import isfinite


def review(qualification,test,retained,windows,upper):
    def check(block,total):
        a,b = block['v136'],block['full']
        for r in (a,b):
            if (r['layouts']!=total or not 0<=r['successes']<=total
                    or not 0<=r['breaches']<=total-r['successes']
                    or not 0.<r['p95_ms']<float('inf')):
                raise ValueError('Bad arm or incomplete panel')
        return a,b
    a,b = check(qualification,12)
    x,y = check(test,108)
    gates = dict(qualification=b['successes']>=max(6,a['successes']),
                 qualification_drift=b['breaches']<=a['breaches'],
                 qualification_latency=b['p95_ms']<80.,retention=bool(retained),
                 joint=y['successes']>=max(82,x['successes']+1),
                 drift=y['breaches']<=x['breaches'],latency=y['p95_ms']<80.,
                 rotation=windows>=30 and upper is not None and isfinite(upper) and 0.<=upper<10.)
    return dict(checks=gates,default='full' if all(gates.values()) else 'v46')
