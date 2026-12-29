"""V128 paired film choices, time alignment and retract-before-replacement checks."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from descent_render import focus,pick,sample_ticks,validate_clock
from tools import descent_replay_video as film


def trial(case,win=True,loss=False,shift=0.,retreat=False,replaced=False,risk=.12):
    event = dict(push=2,retreat=retreat,replaced=replaced,endpoint_mm=shift,
                 blocked=False,top_tip=risk)
    return dict(case=case,reviews=[event],full=dict(success=win),v124=dict(success=loss))


def canceled():
    first = [.4,-.08,.5,0.,.4]
    phase = np.r_[np.zeros(156),np.ones(96),np.full(96,2),np.full(50,3),
                  np.zeros(156),np.ones(44),np.zeros(228)]
    n = len(phase)+1
    check = dict(tick=598,retreat=True)
    plans = [dict(commands=[first]),dict(commands=[],descent128=dict(checks=[check]))]
    log = dict(status='planner stop',plans=plans,ticks=[0,398],actions=[first])
    z = dict(ticks=np.array(log['ticks']),actions=np.array(log['actions']),phase=phase,hz=240,
             q=np.zeros((n,9)),tcp=np.zeros((n,3)),state=np.zeros((n,3,13)),
             goal=np.zeros(2),pre_ticks=np.array([598]))
    return z,log


def review():
    checks = [dict(tick=202,index=0,retreat=True,next=1,stale=False,
                   gap_mm=[2.1,3.6,1.9],limits_mm=[2.,4.,2.]),
              dict(tick=630,index=1,retreat=False,next=1)]
    offers = [dict(index=i) for i in (0,1)]
    return dict(proposed=0,checks=checks,offers=offers)


class Choice(TestCase):
    def test_outcome_first_and_deduplication(self):
        a = trial(0,shift=42.)
        b = trial(1,shift=71.,win=False,loss=True)
        c = trial(2,shift=12.,retreat=True,replaced=True)
        d = trial(3,shift=3.,retreat=True,risk=.8)
        items = [a,b,c,d]
        self.assertEqual(pick(items,'gain'),(a,3))
        self.assertEqual(pick(items,'loss'),(b,1))
        self.assertEqual(pick(items,'retry'),(c,2))
        self.assertEqual(pick(items[:3],'retry'),(c,1))
        self.assertEqual(pick([a],'retry'),(a,1))
        with self.assertRaises(ValueError):
            pick([a],'loss')
        with self.assertRaises(ValueError):
            pick([a,b],'retry')
        with self.assertRaises(ValueError):
            pick(items,'unknown')

    def test_retry_prioritizes_restart_then_probability(self):
        a = trial(0,win=False,risk=.7)
        b = trial(1,win=False,risk=.8)
        self.assertEqual(pick([a,b],'retry'),(b,2))
        b['reviews'].append(dict(push=4,retreat=True,replaced=False,endpoint_mm=0.,top_tip=.002,blocked=False))
        self.assertEqual(focus(b,'retry')['push'],4)
        self.assertEqual(focus(b,'gain')['push'],2)

    def test_aligned_slow_motion_with_clamped_endpoint(self):
        first = dict(end=1320,slow_ticks=[801,929],review_ticks=[841,1269])
        second = dict(first,end=898)
        a,b = sample_ticks(first),sample_ticks(second)
        self.assertEqual((a[-1],b[-1]),(1320,898))
        self.assertEqual([t for t in a if 801<=t<=929],list(range(801,930,2)))
        self.assertIn(841,a)
        self.assertIn(1269,a)
        self.assertEqual(a,sorted(set(a)))
        self.assertTrue(all(min(t,second['end']) in b for t in a))


class Clock(TestCase):
    def test_public_clock_matches_slowdown_pauses_and_last_frame(self):
        meta = dict(slow_ticks=[420,548],event=dict(checked_tick=460,last_check=460))
        rows = {m:dict(end=end,slow_ticks=meta['slow_ticks'],miss=np.array([122.]),peak=np.array([9.]))
                for m,end in zip(film.MODES,(750,920),strict=True)}
        captures = {m:dict(ticks=sample_ticks(row),max_tcp_error_mm=.012) for m,row in rows.items()}
        with patch.object(film,'map_window'):
            timeline,pauses,t = film.schedule(rows,meta)
            clock = film.video_clock(dict(meta,scale_miss=160.,scale_peak=26.),timeline,pauses,t)
            self.assertEqual(clock['frames'],len(timeline)+180)
            self.assertEqual(clock['pause_extra_frames'],{'460':60,'538':30})
            record = dict(selection=meta,capture=captures,physics_steps=0,video=clock)
            film.verify_pair(record,rows,meta)
            with self.assertRaisesRegex(ValueError,'clock'):
                film.verify_pair(dict(record,physics_steps=1),rows,meta)
            with self.assertRaisesRegex(ValueError,'playback'):
                film.verify_pair(dict(record,video=dict(clock,poster_tick=461)),rows,meta)
            captures['full']['ticks'].pop()
            with self.assertRaisesRegex(ValueError,'camera'):
                film.verify_pair(record,rows,meta)

    def test_canceled_approach_is_rendered(self):
        z,log = canceled()
        self.assertEqual(validate_clock(z,log),826)
        self.assertGreater(len(z['phase']),z['ticks'][-1])
        z['phase'][685] = 2
        with self.assertRaisesRegex(ValueError,'withdrawal'):
            validate_clock(z,log)

    def test_future_frame_or_early_start_rejected(self):
        z,log = canceled()
        log['plans'][-1]['descent128']['checks'][0]['tick'] += 1
        with self.assertRaisesRegex(ValueError,'observation'):
            validate_clock(z,log)
        z,log = canceled()
        z['phase'][251] = 2
        with self.assertRaisesRegex(ValueError,'motion'):
            validate_clock(z,log)

    def test_withdrawal_before_new_decision(self):
        stage = review()
        for tick,active,f,label in [(201,0,None,'Approach'),(202,0,0,'Withdraw'),
                                    (429,0,0,'Withdraw'),(430,1,None,'Replacement'),
                                    (629,1,None,'Replacement'),(630,1,1,'Accepted')]:
            offer,frame,status = film.phase(stage,tick)
            self.assertEqual((offer['index'],None if frame is None else frame['index'],status),
                             (active,f,label))
        stage['checks'] = [dict(stage['checks'][0],next=None)]
        self.assertEqual(film.phase(stage,430)[2],'Withdraw')

    def test_margin_accounts_for_occlusion(self):
        _,f,_ = film.phase(review(),202)
        self.assertEqual(film.clearance(f),('red neighbor',3.6,4.))
        self.assertEqual(film.pct(.0001),'<0.1%')
        self.assertEqual(film.pct(.745),'74.5%')
