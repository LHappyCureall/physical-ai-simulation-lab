"""V61 geometric screening, prediction consistency and failure handling."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from clearance_lab import probe, probe_audit, robot
from pose_lab.audit import read
from pose_lab.geometry import CELL
from reach_lab import contact
from recursive_lab.robot import V22_WEIGHTS
from spatial_lab.model import load, push
from unified_lab.arm_score import _scan


def synthetic():
    state = np.zeros((3,7))
    state[:,6] = 1.
    state[:,2] = .116
    state[:,:2] = [[.45,0.],[.605,.07],[.620,-.095]]
    return state,np.array([.58,0.]),tuple(np.zeros((1,2)) for _ in range(3))


class ProbeSafety(unittest.TestCase):
    def test_independent_projection_and_all_scheduled_footprints(self):
        count = 0
        for block in (*robot.ADAPT,*robot.QUALIFY,*robot.BLOCKS):
            _,spec,generate = robot.protocol(block)
            for split in spec:
                layout = robot.arm_layout(split,block)
                for s,g,_ in generate(split):
                    count += 1
                    u = np.r_[s[0,:2]-[.086,0.],s[0,:2]-.005,.4]
                    geometry = contact.frame(s,layout)
                    expected = probe_audit.nominal_gap(s,layout,u)
                    self.assertAlmostEqual(1000*probe.separation(geometry,u[None,:2])[0],expected)
                    axes = Rotation.from_quat(s[:,3:]).as_matrix()[:,:2,:2].transpose(0,2,1)
                    xy = [p[:2]+t@a for p,t,a in zip(s,layout,axes)]
                    for i,j in ((0,1),(0,2),(1,2)):
                        dirs = np.vstack((axes[i],axes[j]))
                        radius = .5*CELL*(np.abs(axes[i]@dirs.T).sum(0)+np.abs(axes[j]@dirs.T).sum(0))
                        gaps = np.abs((xy[i][:,None]-xy[j][None])@dirs.T)-radius
                        self.assertGreater(gaps.max(-1).min(),.001)
        self.assertEqual(count,162)

    def test_archived_descent_contact_does_not_use_rescreened_command(self):
        source = robot.v60.ROOT/'paired/low'
        with np.load(source/'full-000.npz',allow_pickle=False) as z:
            result = probe_audit.measured(z,robot.v60.arm_layout('low'))
        self.assertTrue(result['early'] and result['descent'])
        self.assertEqual(result['first_tick'],214)
        self.assertLess(result['near_mm'],0.)
        self.assertGreater(result['target_Ns'],100.)

    def test_unchanged_clear_stroke_is_copied(self):
        s,g,l = synthetic()
        old = dict(commands=[[.36,0.,.445,0.,.46]],predicted=[s.tolist()])
        out = probe.safe_probe(old,s,g,l,None)
        self.assertFalse(out['clearance']['modified'])
        self.assertAlmostEqual(out['clearance']['after_mm'],65.)
        self.assertEqual(out['commands'],old['commands'])
        out['commands'][0][0] += .1
        self.assertEqual(old['commands'][0][0],.36)
        self.assertNotIn('clearance',old)
        self.assertEqual(probe.safe_probe(dict(commands=[]),s,g,l,None),dict(commands=[]))

    def test_tilted_target_and_occupied_neighbor(self):
        s,g,l = synthetic()
        s[0,3:] = Rotation.from_euler('z',45.,degrees=True).as_quat()
        p = np.array([[.4,0.]])
        gap, = probe.separation(contact.frame(s,l),p)
        self.assertAlmostEqual(gap,.05-.012-.5*CELL*np.sqrt(2.))
        s[2,:2] = [.41,0.]
        gap, = probe.separation(contact.frame(s,l),p)
        self.assertAlmostEqual(gap,-.015)

    def test_sweep_and_alternate_rays(self):
        s,_,l = synthetic()
        geom = contact.frame(s,l)
        # The original line misses the target. Backing up on it cannot help.
        cmd = np.array([.36,.07,.45,.07,.46])
        choices = probe.options(s,geom,cmd)
        self.assertGreater(len(choices),0)
        self.assertTrue(contact.screen(geom,choices,probe.MARGIN).all())
        self.assertLess(np.max(choices[:,1]),cmd[1])
        # A neighbor on the sweep invalidates the direct probe.
        s[1,:2] = [.4,0.]
        self.assertFalse(contact.screen(contact.frame(s,l),np.array([[.36,0.,.45,0.,.46]]))[0])

    def test_blocked_descent_stops_without_a_stale_forecast(self):
        s,g,l = synthetic()
        s[0,0] = .321
        p = dict(commands=[[.30,0.,.35,0.,.4]],cost_m=.1,predicted=[s.tolist()],
                 probe_gain=1.7,sigma_mm=2.,evaluated=108)
        answer = probe.safe_probe(p,s,g,l,None)
        self.assertFalse(answer['clearance']['accepted'])
        self.assertIsNone(answer['clearance']['after_mm'])
        self.assertEqual(answer['commands'],[])
        for key in ('cost_m','predicted','probe_gain','sigma_mm'):
            self.assertNotIn(key,answer)
        with self.assertRaises(ValueError):
            probe.safe_probe(dict(commands=[[.3,0.,.3,0.,.4]]),s,g,l,None)

    def test_v60_low_000_uses_recomputed_spatial_forecast(self):
        folder = robot.v60.ROOT/'paired/low'
        weights = load(V22_WEIGHTS)
        layout = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
        with np.load(folder/'full-000.npz',allow_pickle=False) as z:
            s,g = z['observed'][0],z['goal']
        plan = read(folder/'full-000.json')['plans'][0]
        out = probe.safe_probe(plan,s,g,layout,weights)
        data = out['clearance']
        self.assertTrue(data['modified'] and data['accepted'])
        self.assertEqual(data['original'],plan['commands'][0])
        self.assertLess(data['before_mm'],2.)
        self.assertGreaterEqual(data['after_mm'],8.)
        self.assertEqual(out['evaluated'],plan['evaluated']+data['alternatives'])
        self.assertNotEqual(out['probe_gain'],plan['probe_gain'])
        c = np.array(out['commands'])
        z = np.zeros((1,3,8),'f')
        expected,extras = push(s[None],c,layout,weights,z)
        np.testing.assert_allclose(out['predicted'],expected[:,-1],rtol=0.,atol=1.e-6)
        self.assertAlmostEqual(out['sigma_mm'],1000*extras['rms'][0,-1,0],places=4)
        self.assertTrue(contact.screen(contact.frame(s,layout),c,probe.MARGIN)[0])


if __name__=='__main__':
    unittest.main()
