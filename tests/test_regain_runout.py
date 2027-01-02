"""CPU-only checks for the V173 post-brake estimator and replay."""
import unittest
import numpy as np

from regain_lab import runout


class Runout(unittest.TestCase):
    def setUp(self):
        self.ctrl = runout.Estimator()
        self.start = np.zeros((3,7))
        self.start[:,6] = 1.
        self.goal = np.array([.08,.015])
        self.cmd = np.array([0.,0.,.12,0.,.4])

    def tick(self,t,x=0.,*,brake=True,hidden=False,height=0.,noise=.2):
        y = self.start.copy()
        y[0,:3] = [x,0.,height]
        obs = y.copy()
        if hidden:
            obs[0] = np.nan
        row = dict(stop_latched=brake)
        out = self.ctrl.update(obs,y,self.start,self.start,self.goal,self.cmd,self.start,
                               t,np.zeros(2),np.zeros(2),row,{},dict(vision_sigma_mm=noise))
        self.assertIs(out,row['runout173'])
        return out

    def test_trigger_and_stationary_measurement(self):
        self.assertIsNone(self.tick(48,brake=False))
        first = self.tick(56)
        self.assertEqual(first['elapsed'],0)
        last = self.tick(64)
        self.assertEqual(last['elapsed'],8)
        self.assertTrue(last['request'])
        np.testing.assert_allclose(last['xy_mm'],[80.,15.])
        np.testing.assert_allclose(last['direction'],self.goal/np.linalg.norm(self.goal))
        self.assertEqual((last['forward_mm'],last['left_mm']),(80.,15.))
        self.assertEqual(last['amount_mm'],32.)

    def test_hidden_predictions_cannot_create_velocity(self):
        self.tick(48,.01,brake=False)
        self.tick(56,.01)
        bridged = self.tick(64,.018,hidden=True)
        self.assertEqual(bridged['age'],8)
        np.testing.assert_allclose(bridged['xy_mm'],[62.,15.])
        stale = self.tick(80,.035,hidden=True)
        self.assertFalse(stale['supported'] or stale['request'])
        self.assertEqual(stale['amount_mm'],0.)
        self.tick(96,.045)
        np.testing.assert_array_equal(self.ctrl.velocity,np.zeros(2))

    def test_height_veto_is_sticky(self):
        self.assertFalse(self.tick(48)['supported'])
        self.tick(56,height=.005)
        out = self.tick(64)
        self.assertEqual(out['confidence'],0.)
        self.assertFalse(out['request'] or out['supported'])

    def test_thresholds_and_zero_direction(self):
        for gap,sigma in [(0.,1.),(11.,1.),(30.,10.)]:
            event = runout.issue(np.array([gap,0.]),np.eye(2),sigma,True,0,0)
            self.assertFalse(event['request'])
            self.assertEqual(event['amount_mm'],0.)
            self.assertTrue(np.isfinite(event['direction']).all())

    def test_rotation_covariance(self):
        args = [np.array(p) for p in ((.01,.005),(.5,-.03),(.045,.01),(0.,.002),(.003,.001))]
        def forecast(rot):
            x,v,guide,prior,delta = [rot@a for a in args]
            frame = runout.basis(np.r_[rot@self.cmd[:2],rot@self.cmd[2:4],self.cmd[4]])
            sample = runout.coast(frame,x,v,8.,self.cmd,guide,72.,0.,0.,prior,delta)
            return runout.predict(runout.load(),sample)@frame
        for rot in (np.array([[.6,.8],[-.8,.6]]),np.diag([1.,-1.])):
            np.testing.assert_allclose(forecast(rot),rot@forecast(np.eye(2)),atol=1.e-12)

    def test_invalid_clock_release_and_inputs(self):
        self.tick(48)
        for t in (47,48,48.5,float('nan')):
            with self.assertRaises(ValueError):
                self.tick(t)
        with self.assertRaises(ValueError):
            self.tick(56,brake=False)
        with self.assertRaises(ValueError):
            self.tick(56,noise=float('nan'))
        with self.assertRaises(ValueError):
            runout.basis(np.zeros(5))
        with self.assertRaises(ValueError):
            runout.load()['beta'][0] = 1.

    def test_physical_label_cannot_change_forecast(self):
        from regain_lab.runout_fit import replay
        z = dict(actions=np.array([self.cmd]),observed=self.start[None],goal=self.goal,
                 ticks=np.array([0,160]),phase=np.full(160,2),state=np.zeros((161,3,13)),
                 servo_ticks=np.array([48,56,64]),servo_delta=np.zeros((3,2)),
                 servo_pose=np.stack([self.start]*3))
        events = [dict(tick=t,stop_latched=t>=56) for t in z['servo_ticks']]
        meta = dict(plans=[dict(predicted=[self.start])],events=[events])
        def inspect(**opts):
            return replay(z,meta,0,0,runout.load(),**opts)
        rows = inspect()
        for event,pred in zip(events,[None]+[r['out'] for r in rows],strict=True):
            event['runout173'] = pred
        z['state'][-1,0,0] = .06
        changed = inspect(live=True)
        self.assertEqual(rows[0]['out'],changed[0]['out'])
        self.assertFalse(np.array_equal(rows[0]['actual'],changed[0]['actual']))
        z['servo_pose'][2] = np.nan
        onset = inspect(branch=(56,self.goal))
        self.assertEqual(len(onset),1)
        self.assertEqual(onset[0]['out'],rows[0]['out'])
        np.testing.assert_array_equal(onset[0]['actual'],np.zeros(2))
        with self.assertRaises(ValueError):
            inspect(branch=(57,self.goal))


if __name__=='__main__':
    unittest.main()
