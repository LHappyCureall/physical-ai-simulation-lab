"""Predeclared vetoes. The historical incumbent is V46 in every block."""
from math import isfinite


def review(qualification,test,retained,windows,upper):
    def stats(block,count):
        base,trial = block['v46'],block['full']
        for r in (base,trial):
            if (r['layouts']!=count or not 0<=r['successes']<=count
                    or not 0<=r['breaches']<=count-r['successes']
                    or not 0.<r['p95_ms']<float('inf')):
                raise ValueError('Invalid or incomplete panel')
        return base,trial
    a,b = stats(qualification,12)
    x,y = stats(test,108)
    checks = dict(qualification=b['successes']>=max(6,a['successes']),
                  qualification_drift=b['breaches']<=a['breaches'],
                  qualification_latency=b['p95_ms']<100.,retention=bool(retained),
                  joint=y['successes']>=max(76,x['successes']+1),
                  drift=y['breaches']<=x['breaches'],latency=y['p95_ms']<100.,
                  rotation=windows>=30 and upper is not None and isfinite(upper) and 0.<=upper<10.)
    return dict(checks=checks,default='full' if all(checks.values()) else 'v46')
