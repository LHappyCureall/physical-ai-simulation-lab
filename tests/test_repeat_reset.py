import unittest
import numpy as np
from repeat_lab.reset import verify
from repeat_lab.tape_audit import distance


class RestoreTests(unittest.TestCase):
    def test_strict_drive(self):
        a = {k:np.zeros(1) for k in ('state','q','command','joints','rates','drive','speed',
                                     'masses','inertias','friction')}
        verify(a,a)
        for k in a:
            for bad in (np.nan,.001):
                with self.assertRaises(ValueError):
                    verify(a,dict(a,**{k:np.array([bad])}))
        with self.assertRaises(ValueError):
            verify(a,{})

    def test_contact_pairs_and_pose(self):
        a = dict(state=np.zeros((3,3,13)),paddle=np.zeros((2,3)),contact=np.zeros((2,3,3)),
                 q=np.zeros((3,9)),tcp=np.zeros((3,3)))
        a['state'][:,:,6] = 1.
        b = {k:v.copy() for k,v in a.items()}
        self.assertTrue(distance(a,b)['exact'])
        b['state'][:,:,6] = -1.
        b['state'][1,1,1] = .012
        b['contact'][1,1,2] = b['contact'][1,2,1] = .03
        d = distance(a,b)
        self.assertFalse(d['exact'])
        self.assertEqual(d['max_mm'],12.)
        self.assertEqual(d['final_mm'],0.)
        self.assertEqual(d['max_deg'],0.)
        self.assertEqual(d['first_mismatch'],1)
        self.assertEqual(d['impulse_l1_Ns'],.03)
