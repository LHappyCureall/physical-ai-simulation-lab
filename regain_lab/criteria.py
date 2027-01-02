"""Separate provisional eligibility from permanent promotion."""
from math import isfinite


def review(gate,paired,exact_pairs,windows,upper,twins,routes,retained,credit):
    def check(block,total):
        a,b = block['v148'],block['full']
        for r in (a,b):
            if (r['layouts']!=total or not 0<=r['successes']<=total
                    or not 0<=r['breaches']<=total-r['successes']
                    or not 0.<r['p95_ms']<float('inf')):
                raise ValueError('Invalid arm or incomplete panel')
        return a,b
    a,b = check(gate,24)
    x,y = check(paired,108)
    checks = dict(qualification=b['successes']>=max(12,a['successes']),
                  qualification_drift=b['breaches']<=a['breaches'],
                  qualification_latency=b['p95_ms']<80.,exact_pairs=exact_pairs==76,
                  closed_loop_repeat=twins==12,retention=retained is True,
                  improved_actions=(credit['stable_wins']>0 and credit['ever_lost']==0
                                    and credit['distinct_starts']>=3),
                  joint=y['successes']>=max(82,x['successes']+1),
                  paired_gain=paired['gain_ci_pp'][0]>0.,
                  drift=y['breaches']<=x['breaches'],latency=y['p95_ms']<80.,
                  rotation=windows>=30 and upper is not None and isfinite(upper) and 0.<=upper<10.)
    prev = paired['v172']
    check(dict(v148=prev,full=y),108)
    checks['previous'] = (paired['previous_ci_pp'][0]>0. and y['successes']>prev['successes']
                          and y['breaches']<=prev['breaches'])
    allowed = all(checks.values())
    scenes = {}
    for s,metrics in paired['families'].items():
        start = routes['paired']['scenes'][s]['start']
        same = all(routes[k]['scenes'][s]['end']=='full' for k in ('deploy','paired'))
        m,n = check(metrics,27)
        good = n['successes']>=m['successes'] and n['breaches']<=m['breaches'] and n['p95_ms']<80.
        scenes[s] = 'full' if allowed and start=='full' and same and good else 'v46'
    if len(scenes)!=4:
        raise ValueError('Missing scene')
    return dict(checks=checks,scenes=scenes,default='full' if set(scenes.values())=={'full'} else 'v46')
