import unittest
from types import SimpleNamespace
import numpy as np
from pose_lab.protocol import path
from refine_lab.servo import ramp
from pulse_lab.stop import Stop, Envelope, BrakePath, verify_path, HZ


class PredictiveStop(unittest.TestCase):
    def setUp(self):
        self.cmd = np.array([.42,-.03,.54,-.03,.40])
        self.ctrl = Stop()

    def tick(self,tick,a,b=0.,*,hidden=False,enabled=True,forecast=21.,delta=(.002,.003)):
        start = np.zeros((3,7))
        pose = start.copy()
        pose[1:,0] = np.array([a,b])*.001
        bridge = pose.copy()
        if hidden:
            pose[1] = np.nan
        row = dict(forecast_mm=forecast,latched=False,trim_mm=0.)
        out = self.ctrl.apply(pose,bridge,start,start,None,self.cmd,None,tick,np.zeros(2),
                              np.array(delta),row,{}, {},enabled)
        return row,out

    def test_forward_suppression_and_latch(self):
        self.tick(48,5.)
        event,delta = self.tick(56,13.)
        self.assertEqual(event['stop_body'],1)
        self.assertTrue(event['stop_alarm'] and event['stop_latched'] and event['latched'])
        np.testing.assert_allclose(delta,[0.,.003])
        event,delta = self.tick(112,0.,delta=(-.006,.002))
        self.assertTrue(event['stop_latched'])
        self.assertFalse(event['stop_alarm'])
        np.testing.assert_array_equal(delta,[-.006,.002])

    def test_ablation_warns_without_actuation(self):
        self.tick(48,5.,enabled=False)
        event,delta = self.tick(56,13.,enabled=False)
        self.assertTrue(event['stop_alarm'])
        self.assertFalse(event['stop_latched'] or event['latched'])
        np.testing.assert_array_equal(delta,[.002,.003])

    def test_no_cross_body_alert(self):
        self.tick(48,0.,18.)
        event,_ = self.tick(56,7.,18.)
        self.assertFalse(event['stop_alarm'])
        event,_ = self.tick(64,15.,18.,forecast=6.)
        self.assertFalse(event['stop_alarm'])

    def test_stale_and_invalid_timing(self):
        self.tick(48,1.)
        self.tick(56,8.)
        event,_ = self.tick(76,17.,hidden=True)
        self.assertFalse(event['stop_alarm'])
        with self.assertRaises(ValueError):
            self.tick(76,18.)

    def test_recent_occlusion_coasts_from_measured_motion(self):
        self.tick(48,3.)
        self.tick(56,9.)
        self.assertTrue(self.tick(60,12.,hidden=True)[0]['stop_latched'])

    def test_too_late_for_forward_cut(self):
        self.tick(80,10.)
        event,_ = self.tick(92,19.)
        self.assertTrue(event['stop_alarm'])
        self.assertFalse(event['stop_latched'])

    def test_direction_invariant_limit(self):
        for u in [np.array([.6,.8]),np.array([-.8,.6])]:
            side = np.array([-u[1],u[0]])
            env = Envelope(np.r_[0.,0.,u*.1,.44])
            along = []
            for i in range(1,10):
                xy = .001*i*u+.0001*i*side
                actual,removed = env.advance(np.r_[xy,.10+i/100.],i>=3)
                along.append(1000*actual[:2]@u)
                self.assertAlmostEqual(actual[:2]@side,.0001*i)
                self.assertAlmostEqual(removed,i-along[-1])
                self.assertAlmostEqual(actual[2],.10+i/100.)
            np.testing.assert_allclose(along,[1,2,2.75,3.25,3.5,3.5,3.5,3.5,3.5])
            retreat,removed = env.advance(np.r_[.002*u,.18],True)
            self.assertAlmostEqual(removed,0.)
            self.assertAlmostEqual(retreat[:2]@u,.002)

    def test_saved_targets_and_archive_wrapper(self):
        class Arm:
            def controlled(self,cmd,*,policy):
                self.frames = {'phase':[]}
                current = desired = np.zeros(2)
                for i in range(1,round(HZ*(cmd[4]+.16))+1):
                    if i==61:
                        policy.policy.stop.latched = True
                        desired = np.array([-.001,.002])
                    target = path(cmd,i/HZ)
                    current = ramp(current,desired,int(HZ*cmd[4])-i+1)
                    target[:2] += current
                    self.step(target,'push' if i<=int(HZ*cmd[4]) else 'lift')

            def step(self,target,phase):
                self.frames['phase'].append(2 if phase=='push' else 3)

        class Trace(BrakePath,Arm):
            pass

        trace = Trace()
        trace.controlled(self.cmd,policy=SimpleNamespace(policy=SimpleNamespace(stop=self.ctrl)))
        z = {k:np.asarray(v) for k,v in trace.frames.items()}
        z.update(actions=[self.cmd],ticks=[0,len(z['phase'])],servo_ticks=[60],
                 servo_delta=np.array([[-.001,.002]]))
        log = dict(events=[[dict(stop_latched=True,stop_alarm=True)]])
        out = verify_path(z,log)
        self.assertGreater(max(p[-1] for p in out),10.)
        z['brake_path'][-1,1] += .0001
        with self.assertRaises(AssertionError):
            verify_path(z,log)


class MechanicalIsolation(unittest.TestCase):
    def test_prefix_includes_the_intervention_state(self):
        from pulse_lab import isolate as a
        cmd = np.array([.42,-.03,.54,-.03,.40])
        count = round(HZ*(cmd[4]+.16))
        phase = np.r_[0,np.repeat(2,96),np.repeat(3,count-96)]
        z = dict(ticks=[0,1,count+1],actions=[cmd,cmd],phase=phase,goal=np.array([.4,0.]),
                 servo_ticks=[61],servo_delta=[np.zeros(2)])
        for key,shape in [('state',(3,13)),('tcp',(3,)),('q',(9,)),
                          ('paddle',(3,)),('contact',(3,3))]:
            z[key] = np.zeros((len(phase)+int(key in a.STATE),*shape))
        job = dict(push=2,onset=61)
        tape = {k:z[k][1:].copy() for k in a.STATE+a.TICK}
        tape['targets'] = np.array(a.reconstruct(cmd,1,{},61))
        tape['state'][61,0,0] = .04
        self.assertGreater(a.verify(z,job,tape,True)['max_cut_mm'],0.)
        with self.assertRaises(AssertionError):
            a.verify(z,job,tape,False)
        tape['state'][60,0,0] = .02
        with self.assertRaises(AssertionError):
            a.verify(z,job,tape,True)

    def test_mechanical_tradeoff_direction(self):
        from pulse_lab.isolate import summary
        def branch(peak,distance):
            return dict(peak_mm=peak,breach=peak>20.,final_mm=distance)
        result = summary([dict(original=branch(26.,4.),limited=branch(14.,21.)),
                          dict(original=branch(18.,12.),limited=branch(17.,7.))])
        self.assertEqual(result['fewer'],1)
        self.assertEqual(result['added'],0)
        self.assertEqual(result['nearer'],1)
        self.assertEqual(result['limited']['final_mm'],14.)
