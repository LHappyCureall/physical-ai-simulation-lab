"""Check the endpoint pairing and ordering denominators in the frozen branch audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lateral_lab import branch_policy as audit


def arm(mm,value,guess,predicted):
    estimate = dict(lateral_mm=guess,value=predicted)
    pred = dict(weights=estimate,control=estimate,seed=estimate,solver=dict(lateral_mm=mm))
    return dict(truth=dict(lateral_mm=mm,value=value),pred=pred)


class AlternativeLabels(TestCase):
    def test_order_preserves_pair_sign_and_thresholds(self):
        p = dict(arms=[arm(20.,.5,21.,.1),arm(10.,-.3,11.,.9)])
        q = dict(arms=[arm(20.,-.8,19.,.1),arm(28.,-.5,10.,.9)])
        t = dict(arms=[arm(16.,0.,2.,-.1),arm(17.,.1,90.,.1)])
        out = audit.summary([p,q,t])
        self.assertEqual(out['pairs'],3)
        self.assertEqual(out['lateral_mm']['separated'],2)
        self.assertEqual(out['lateral_mm']['solver']['correct'],2)
        self.assertEqual(out['lateral_mm']['weights']['correct'],1)
        self.assertEqual(out['value']['separated'],2)
        self.assertEqual(out['value']['weights']['correct'],1)
        self.assertAlmostEqual(out['value']['mean_first_minus_second'],.4/3.)
        self.assertEqual(audit.summary([]),dict(pairs=0))

    def test_near_ties_count_in_forecast_error(self):
        out = audit.summary([dict(arms=[arm(2.,0.,5.,1.),arm(2.,.05,1.,.05)])])
        self.assertEqual(out['value']['separated'],0)
        self.assertEqual(out['lateral_mm']['separated'],0)
        self.assertAlmostEqual(out['lateral_mm']['weights']['mae'],2.)
        self.assertAlmostEqual(out['value']['control']['rmse'],np.sqrt(.5))

    def test_trajectory_hash(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            stem = base/'sample'
            stem.with_suffix('.json').write_text('{}',encoding='utf8')
            data = {k:np.zeros(1) for k in ('state','ticks','goal','actions','observed')}
            np.savez(stem.with_suffix('.npz'),**data)
            hashes = {f.name:audit.digest(f) for f in base.iterdir()}
            self.assertEqual(set(audit.verified(stem,base,hashes)[1]),set(data))
            stem.with_suffix('.json').write_text('[]',encoding='utf8')
            with self.assertRaises(ValueError):
                audit.verified(stem,base,hashes)
