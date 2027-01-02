import unittest

from regain_lab import criteria,planner,impact,robot,routing,replay


def gate(a,b,time=65):
    def record(v):
        return dict(success=v==1,breach=v<0,profile=[time])
    return [dict(v148=record(i),full=record(j)) for i,j in zip(a,b,strict=True)]


class Policy(unittest.TestCase):
    def test_held_out_repeated_guard(self):
        h = dict(executions=36,selected=20,baseline=20,breaches=2,baseline_breaches=2,
                 floor=0.,return_gain=.005)
        def check(**changes):
            return routing.eligible(dict(retention_ok=True,partitions=dict(holdout=dict(h,**changes))))
        self.assertTrue(check())
        self.assertFalse(check(breaches=3))
        self.assertFalse(check(selected=19))
        self.assertFalse(check(floor=-.01))

    def test_qualification(self):
        base = [1,1,1,1,0,0]
        gain = [1,1,1,1,1,0]
        self.assertEqual(routing.qualify(gate(base,gain),True)['start'],'full')
        self.assertEqual(routing.qualify(gate(base,gain),False)['start'],'v148')
        for other in (base,[1,1,1,0,1,1],[1,1,1,1,1,-1]):
            self.assertEqual(routing.qualify(gate(base,other),True)['start'],'v148')
        self.assertEqual(routing.qualify(gate(base,gain,80),True)['start'],'v148')
        with self.assertRaises(ValueError):
            routing.qualify(gate(base,gain)[:-1],True)

    def test_rollback_is_prospective(self):
        r = routing.Router('full')
        self.assertEqual(r.select(0),'full')
        with self.assertRaises(ValueError):
            r.select(1)
        r.observe(True,False)
        self.assertEqual(r.select(1),'full')
        r.observe(False,False)
        self.assertEqual(r.select(2),'v148')
        r.observe(True,False)
        self.assertEqual([a['rollback'] for a in r.rows],[False,True,False])
        self.assertEqual(r.active,'v148')
        with self.assertRaises(ValueError):
            r.observe(True,False)

    def test_separate_scene(self):
        a,b = routing.Router('full'),routing.Router('full')
        a.select(0)
        a.observe(False,True)
        self.assertEqual(a.select(1),'v148')
        self.assertEqual(b.select(0),'full')

    def test_risk_only_bonus_is_removed(self):
        from brake_lab.utility import charge
        original = dict(gain=0.,dual=0.,prob=0.)
        new = dict(original,prior=original,branch=dict(return_mean=-.07,change=.2))
        new['gain'] = .2
        fee = charge(new)
        row = dict(rl=new,rl_m=fee,fee_m=.003+fee,total_m=.012+fee)
        planner.require_progress([None,row])
        self.assertAlmostEqual(row['total_m'],.012+charge(new,True))
        self.assertEqual(new['gain'],0.)
        self.assertEqual(new['branch']['reason'],'raw return veto')

    def test_gain_ablation(self):
        def row(cost,gain):
            prior = dict(gain=0.,dual=0.,prob=0.)
            return dict(total_m=cost,rl_m=-.01*gain,rl=dict(prior=prior),blocked=False)
        choices = [row(.002,0.),row(.001,.30),None,dict(blocked=True)]
        d = dict(proposed=1,selected=1,rows=choices)
        plan = dict(commands=[[1]],descent128=d)
        r = impact.choices(plan)
        self.assertEqual((r['full'],r['norl'],r['survived']),(1,0,True))
        self.assertEqual(r['valid'],2)
        d['selected'] = 0
        self.assertFalse(impact.choices(plan)['survived'])
        d['proposed'] = 0
        with self.assertRaises(ValueError):
            impact.choices(plan)

    def test_contact_experts(self):
        obs = dict(vision_missing=0,vision_sigma_mm=.17)
        def select(peak=1.,reverse=0.,tail=.04,brake=False):
            return planner.expert('full',0.,reverse,tail,obs,peak,brake)
        self.assertEqual(select(),'joint')
        self.assertEqual(select(reverse=.5),'damped')
        self.assertEqual(select(tail=.4),'guard')
        self.assertEqual(select(brake=True),'guard')
        self.assertEqual(select(10.),'guard')
        obs['vision_missing'] = 1
        self.assertEqual(select(),'guard')

    def test_dynamic_roster(self):
        modes = ['full','v148','v148']
        meta = dict(block='deploy',split='low',modes=['auto'],route=[dict(chosen=m) for m in modes],
                    recordings=[f'{m}-{i:03d}' for i,m in enumerate(modes)])
        entries = replay.roster(meta,'deploy','low')
        self.assertEqual(len(entries),3)
        meta['route'][0]['chosen']='v148'
        with self.assertRaises(ValueError):
            replay.roster(meta,'deploy','low')

    def test_promotion_is_fail_closed(self):
        def metrics(n):
            return dict(v148=dict(layouts=n,successes=n-2,breaches=0,p95_ms=70.),
                        full=dict(layouts=n,successes=n-1,breaches=0,p95_ms=70.))
        q,p = metrics(24),metrics(108)
        p['previous_ci_pp'] = [.1,2.]
        p['v172'] = p['v148'].copy()
        p['gain_ci_pp'] = [.1,2.]
        p['families'] = {s:metrics(27) for s in robot.FAMILIES}
        routes = {b:dict(scenes={s:dict(start='full',end='full') for s in robot.FAMILIES})
                  for b in ('deploy','paired')}
        def review(error,retained=True,wins=1):
            return criteria.review(q,p,76,36,error,12,routes,retained,dict(stable_wins=wins,ever_lost=0,distinct_starts=3))
        self.assertEqual(review(9.9)['default'],'full')
        self.assertEqual(review(10.)['default'],'v46')
        self.assertEqual(review(8.,False)['default'],'v46')
        self.assertEqual(review(8.,wins=0)['default'],'v46')
        routes['deploy']['scenes']['west']['end']='v148'
        result = review(9.9)
        self.assertEqual(result['default'],'v46')
        self.assertEqual(result['scenes']['west'],'v46')
        self.assertEqual(result['scenes']['high'],'full')

        p['gain_ci_pp'][0] = 0.
        self.assertEqual(review(9.)['scenes']['high'],'v46')

    def test_event_samples(self):
        frames = list(range(16,280,8))
        extra = planner.extra_ticks(frames,1.)
        self.assertTrue(extra)
        self.assertFalse(extra.intersection(frames))
        self.assertEqual(min(extra),76)
        self.assertLessEqual(max(extra),264)
        self.assertFalse(planner.extra_ticks([0,4,8],.3))
        with self.assertRaises(ValueError):
            planner.extra_ticks(frames,float('nan'))

    def test_attribution_cannot_count_one_layout_twice(self):
        a,b = list(impact.assignments('high',[7]))
        self.assertNotEqual(a[2],b[2])
        self.assertEqual(a[3],b[3][::-1])
        def pair(k,win=True):
            return dict(split='high',case=7,repeat=k,prefix='a',changed=True,
                        full=dict(action=[1],success=win),norl=dict(action=[2],success=not win))
        self.assertEqual(impact.repeated([pair(0),pair(1)]),
                         dict(distinct_starts=1,stable_wins=1,ever_lost=0))
        self.assertEqual(impact.repeated([pair(0),pair(1,False)])['ever_lost'],1)
        with self.assertRaises(ValueError):
            impact.repeated([pair(0),pair(0)])

    def test_nested_replay(self):
        r = dict(request=True,xy_mm=[1.,2.],age=1)
        def check(**kw):
            replay.event_match([dict(runout173=r)],[dict(runout173=dict(r,**kw))],'stop')
        check(xy_mm=[1.000001,2.])
        for k in [dict(request=1),dict(xy_mm=[.99,2.]),dict(age=2)]:
            with self.assertRaises(ValueError):
                check(**k)
