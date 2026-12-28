"""V112 evidence tests without Kit or CUDA."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rescue_lab import robot,score,score_replay
from rescue_lab.score_protocol import (CONTROLS,INTERVENTIONS,generation,paired_generation,policy,
    compare_live,recovery,roster,screening,validate_record,verify_cases,verify_schedule)


def command(y):
    return [.4,y,.47,y,.4]


def example(mode='full'):
    proposal = dict(command=command(.1),body=1,kept=True)
    cap = 40 if mode=='fixed' else 36
    batch = dict(mode=mode,device='cuda',cap=cap,candidates=65,retained=cap,hypotheses=5,
                 indices=[*range(cap-1),64],scores_mm=[5.]*65,uncertain=True,
                 allow_neighbor=True,adaptive=mode!='fixed',generated=1,kept=1,selected=True,
                 support=.6,cutoff=.4,fallback=False,cautious=False,proposals=[proposal])
    # Two queues share one generated command and a third starts with a stock command.
    pool = [dict(first=command(.1 if i else 0.),body=int(i>0),feasible=True,
                 generated=bool(i),costs=dict.fromkeys(INTERVENTIONS,c))
            for i,c in enumerate((.013,.010,.011))]
    pool[0]['costs']['base'] = .009
    return dict(vector=batch,stroke=1,queue_length=2,deployed=policy(mode),stage='align',planning_ms=77.,
                fees=dict(generated=True,total_m=.010,world_skipped=False,
                          radius_deg=None if mode=='norisk' else 12.,
                          tail_prob=None if mode=='norisk' else .1),
                angular=None if mode=='norisk' else dict(source='ranked',radius_deg=12.,tail_prob=.1),
                body=1,review=pool,issued=command(.1),verified=3,allowed=3,
                selected_index=1,prior_index=0,tandem_index=1)


def row(s):
    return dict(searches=[s],actions=[command(.02),command(.1)],success=True,peak_mm=19.)


class RescueAudit(TestCase):
    def test_schedule_and_partial_replay(self):
        self.assertEqual(verify_schedule(robot,'ablate')[1],CONTROLS)
        self.assertEqual({(b,s):len(m)*len(list(rows)) for _,b,s,m,rows in score_replay.jobs(Path('.'))},
                         {(b,s):n for b,n in [('paired',54),('ablate',15)] for s in robot.FAMILIES})
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'),block='paired',publish=True)
        items = [dict(block='paired',split=s,case=i,v46={},full={}) for s,i in roster('paired')]
        verify_cases(dict(layouts=108,cases=items),'paired')
        items[-1] = items[-2]
        with self.assertRaises(ValueError):
            verify_cases(dict(layouts=108,cases=items),'paired')

    def test_budget_and_modes(self):
        self.assertEqual([policy(k) for k in CONTROLS],['full','full','noworld','full','full'])
        for mode in CONTROLS:
            validate_record(example(mode),mode)
        for mode in ('nogen','v46'):
            with self.assertRaises(ValueError):
                validate_record(example(mode),mode)
        for key,value in [('device','unknown'),('retained',41),('hypotheses',4),('generated',0),
                          ('adaptive',False),('mode','fixed'),('allow_neighbor',False),('kept',0),
                          ('selected',False),('cautious',True),('support',float('nan')),('fallback',True)]:
            s = example()
            s['vector'][key] = value
            with self.assertRaises(ValueError):
                validate_record(s,'full')

    def test_exact_provenance_after_refinement(self):
        for key,value in [('body',0),('first',command(.1000001)),('generated',False)]:
            s = example()
            s['review'][2][key] = value
            with self.assertRaises(ValueError):
                validate_record(s,'full')
        with self.assertRaises(ValueError):
            validate_record(dict(example(),stroke=2),'full')
        s = example()
        q = s['vector']
        q['proposals'].append(deepcopy(q['proposals'][0]))
        q.update(generated=2,kept=2)
        with self.assertRaises(ValueError):
            validate_record(s,'full')

    def test_queue_and_command_counts_are_distinct(self):
        group = row(example())
        report = screening([group],'full')
        a = report['all']
        self.assertEqual((a['generated'],a['kept'],a['reviewed'],a['selected']),(1,1,2,1))
        self.assertEqual((a['neighbor_proposals'],a['neighbor_kept'],a['neighbor_feasible']),(1,1,2))
        self.assertEqual((a['neighbor'],a['reranked'],a['alternative']),(1,1,1))
        self.assertAlmostEqual(a['median_gap_mm'],3.)
        self.assertEqual(report['by_push']['3']['calls'],0)
        self.assertEqual(generation(group),'selected')
        result = paired_generation([dict(full=group,v46=dict(success=False,peak_mm=25.))])
        self.assertEqual(result['selected']['gained'],1)

    def test_omitted_and_rejected_commands(self):
        r = row(example())
        s = r['searches'][0]
        s['vector']['selected'] = False
        s['fees']['generated'] = False
        s.update(selected_index=0,body=0,issued=command(0.))
        self.assertEqual(generation(r),'alternative')
        s['review'][1]['feasible'] = s['review'][2]['feasible'] = False
        self.assertEqual(generation(r),'kept')
        s.update(queue_length=0,issued=None,selected_index=None,allowed=0,angular=None)
        s['review'][0]['feasible'] = False
        s.pop('fees')
        r['actions'].pop()
        self.assertEqual(generation(r),'no_second')
        with self.assertRaises(ValueError):
            screening([r],'full')
        s['vector']['mode'] = 'norecovery'
        self.assertEqual(screening([r],'norecovery')['all']['issued'],0)

    def test_counterfactual_generator_checkpoint(self):
        s = example('nolearn')
        p = dict(horizon=dict(vector=s['vector'],finalists=s['review'],warning=s['angular']),estimated_friction=.25)
        states = np.zeros((2,3,7))
        states[:,:,6] = 1.
        layout = [np.zeros((1,2))]*3
        old,new = object(),object()
        kwargs = dict(net=None,weights=dict(control=old,model=new),layout=layout)
        with patch('rescue_lab.score.previous.review'), patch('rescue_lab.score.learn.propose') as propose, \
                patch('rescue_lab.score.learn.support',return_value=.6) as support, \
                patch('rescue_lab.score.learn.threshold',return_value=.4):
            propose.return_value = np.array([command(.1)]),np.array([1])
            score.review(s,p,'nolearn',states,np.array([.6,0.]),**kwargs)
            self.assertIs(propose.call_args.args[0],old)
            propose.return_value = np.array([command(.11)]),np.array([1])
            with self.assertRaises(AssertionError):
                score.review(s,p,'nolearn',states,np.array([.6,0.]),**kwargs)
            propose.return_value = np.array([command(.1)]),np.array([1])
            support.return_value = .601
            with self.assertRaises(AssertionError):
                score.review(s,p,'nolearn',states,np.array([.6,0.]),**kwargs)

    def test_low_support_preserves_candidates(self):
        for mode in ('full','fixed','nolearn'):
            s = example(mode)
            v = s['vector']
            extra = 0 if mode=='nolearn' else 8
            cap = v['cap']+extra
            v.update(support=.3,fallback=bool(extra),cap=cap,retained=cap,indices=[*range(cap-1),64])
            a = screening([row(s)],mode)['all']
            self.assertEqual((a['support_extra'],a['admitted'],a['supported'],a['selected']),(extra,1,1,1))
            self.assertAlmostEqual(a['admitted_brier'],.49)

    def test_recovery_uses_only_rejected_primary(self):
        s = example()
        p = [dict(f,feasible=False,peak_mm=21.) for f in s['review']]
        s['rescue'] = dict(primary=dict(review=p,solver=dict(ticks=600)),proposed=19,retained=16,success=True)
        s.update(review=s['review'][:1],issued=command(0.),queue_length=1,selected_index=0,verified=1,
                 solver=dict(ticks=1260),
                 body=0,allowed=1,angular=dict(source='single',radius_deg=16.,tail_prob=.12))
        s['vector']['selected'] = False
        s['fees'].update(generated=False,radius_deg=None,tail_prob=None)
        self.assertEqual(generation(row(s)),'rescued')
        summary = screening([row(s)],'full')['all']
        self.assertEqual((summary['reviewed'],summary['supported'],summary['selected']),(2,0,0))
        stats = recovery([row(s)])
        self.assertEqual((stats['issued'],stats['passed'],stats['added_solver_ticks']),(1,1,600))
        self.assertEqual((stats['retry_solver_ticks'],stats['all_search_solver_ticks']),(1260,1860))
        p[-1]['peak_mm'] = 20.
        with self.assertRaises(ValueError):
            validate_record(s,'full')

    def test_shortcut_warning_must_match_independent_forecast(self):
        s = example()
        s['angular']['source'] = 'shortcut'
        s['fees'].update(radius_deg=None,tail_prob=None,world_skipped=True)
        data = dict(cases=[dict(split='low',case=0,full=row(s))])
        forecasts = [dict(split='low',case=0,windows=[dict(push=2,steps=[dict(s['angular'])])])]
        self.assertEqual(compare_live(data,'full',forecasts),1)
        s['angular']['radius_deg'] += .1
        with self.assertRaises(ValueError):
            compare_live(data,'full',forecasts)
        s['angular'] = None
        with self.assertRaises(ValueError):
            validate_record(s,'full')

    def test_fallback_boundary(self):
        s = example()
        v = s['vector']
        v['support'] = v['cutoff']
        validate_record(s,'full')
        v['support'] -= .001
        with self.assertRaises(ValueError):
            validate_record(s,'full')
        v.update(candidates=1,indices=[0],retained=1,scores_mm=[7.])
        validate_record(s,'full')  # no standard pool

    def test_prior_warning_changes_only_immediate_search(self):
        for mode in ('full','fixed','norisk'):
            s = example(mode)
            t = deepcopy(s)
            t['stroke'] += 1
            t['fees']['generated'] = False
            for f in t['review']:
                f['generated'] = False
            cap = {'full':42,'norisk':36,'fixed':40}[mode]
            t['vector'].update(generated=0,kept=0,selected=False,proposals=[],support=None,
                               cutoff=None,allow_neighbor=False,cautious=mode!='norisk',
                               cap=cap,retained=cap,indices=list(range(cap)))
            u = deepcopy(t)
            u['stroke'] += 1
            cap = 40 if mode=='fixed' else 36
            u['vector'].update(cautious=False,cap=cap,retained=cap,indices=list(range(cap)))
            for radius,prob in ((20.,.149),(19.,.15)):
                if mode!='norisk':
                    s['fees'].update(radius_deg=radius,tail_prob=prob)
                    s['angular'].update(radius_deg=radius,tail_prob=prob)
                a = screening([dict(row(s),searches=[s,t,u])],mode)['all']
                self.assertEqual(a['expanded'],int(mode=='full'))
                self.assertEqual(a['extra_retained'],6 if mode=='full' else 0)
            if mode=='full':
                v = t['vector']
                v.update(candidates=37,retained=37,indices=list(range(37)),scores_mm=[5.]*37)
                partial = screening([dict(row(s),searches=[s,t,u])],mode)['all']
                self.assertEqual(partial['extra_retained'],1)
            s['angular'] = None
            if mode!='norisk':
                with self.assertRaises(ValueError):
                    screening([dict(row(s),searches=[s,t,u])],mode)
