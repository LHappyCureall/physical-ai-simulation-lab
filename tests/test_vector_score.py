"""V104 evidence tests without Kit or CUDA."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from vector_lab import robot,score,score_replay
from vector_lab.score_protocol import (CONTROLS,INTERVENTIONS,generation,paired_generation,policy,
    roster,screening,validate_record,verify_cases,verify_schedule)


def command(y):
    return [.4,y,.47,y,.4]


def example(mode='full'):
    proposal = dict(command=command(.1),body=1,kept=True)
    cap = 40 if mode=='fixed' else 36
    batch = dict(mode=mode,device='cuda',cap=cap,candidates=65,retained=cap,hypotheses=5,
                 indices=[*range(cap-1),64],scores_mm=[5.]*65,uncertain=True,
                 allow_neighbor=True,adaptive=mode!='fixed',generated=1,kept=1,selected=True,
                 proposals=[proposal])
    # Two queues share one generated command and a third starts with a stock command.
    pool = [dict(first=command(.1 if i else 0.),body=int(i>0),feasible=True,
                 generated=bool(i),costs=dict.fromkeys(INTERVENTIONS,c))
            for i,c in enumerate((.013,.010,.011))]
    pool[0]['costs']['base'] = .009
    return dict(vector=batch,stroke=1,queue_length=2,deployed=mode,stage='align',planning_ms=77.,
                fees=dict(generated=True,total_m=.010),
                body=1,review=pool,issued=command(.1),verified=3,allowed=3,
                selected_index=1,prior_index=0,tandem_index=1)


def row(s):
    return dict(searches=[s],actions=[command(.02),command(.1)],success=True,peak_mm=19.)


class VectorAudit(TestCase):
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
        for mode in ('full','norl','fixed','noworld'):
            validate_record(example(mode),mode)
        for mode in ('nogen','v46'):
            with self.assertRaises(ValueError):
                validate_record(example(mode),mode)
        for key,value in [('device','unknown'),('retained',41),('hypotheses',4),('generated',0),
                          ('adaptive',False),('mode','fixed'),('allow_neighbor',False),('kept',0),
                          ('selected',False)]:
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
        s.update(queue_length=0,issued=None,selected_index=None)
        s.pop('fees')
        r['actions'].pop()
        self.assertEqual(generation(r),'no_second')
        self.assertEqual(screening([r],'full')['all']['issued'],0)

    def test_counterfactual_generator_checkpoint(self):
        s = example('norl')
        p = dict(horizon=dict(vector=s['vector'],finalists=s['review']),estimated_friction=.25)
        states = np.zeros((2,3,7))
        states[:,:,6] = 1.
        layout = [np.zeros((1,2))]*3
        old,new = object(),object()
        kwargs = dict(net=None,weights=dict(control=old,model=new),layout=layout)
        with patch('vector_lab.score.previous.review'),patch('vector_lab.score.learn.propose') as propose:
            propose.return_value = np.array([command(.1)]),np.array([1])
            score.review(s,p,'norl',states,np.array([.6,0.]),**kwargs)
            self.assertIs(propose.call_args.args[0],old)
            propose.return_value = np.array([command(.11)]),np.array([1])
            with self.assertRaises(AssertionError):
                score.review(s,p,'norl',states,np.array([.6,0.]),**kwargs)
