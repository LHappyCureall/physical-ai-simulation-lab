from unittest import TestCase


class Panel(TestCase):
    def test_eligibility_rejects_reused_case(self):
        from choice_lab.spin_rollout import verify_cases
        rows = [dict(split=s,case=i,v148={},full={})
                for s in ('low','high','west','east') for i in range(27)]
        verify_cases(dict(cases=rows))
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            verify_cases(dict(cases=rows))

    def test_selected_forecast_depends_on_arm(self):
        from choice_lab.spin_rollout import compare_live
        def sample(prob,radius):
            return dict(searches=[dict(queue_length=2,stroke=1,
                                      angular=dict(tail_prob=prob,radius_deg=radius))])
        record = dict(split='high',case=4)
        study = dict(cases=[dict(record,full=sample(.06,12.),v148=sample(.05,14.))])
        step = dict(radius_deg=12.,tail_prob=.06,radius_reference_deg=14.,tail_reference_prob=.05)
        cases = [dict(record,windows=[dict(push=2,steps=[step])])]
        for mode in ('v148','full'):
            self.assertEqual(compare_live(study,mode,cases),1)
        step['tail_prob'] += .002
        with self.assertRaises(ValueError):
            compare_live(study,'full',cases)

    def test_live_v159_mixture(self):
        from choice_lab.spin_rollout import verify_hypotheses
        estimate = dict(angular_mass=[.25,.25,.50],angular_peak=[-.20,.01,.30],
                        angular_yaw_deg=[-2.,0.,8.],momentum_mean=.1025,momentum_sd=.2,
                        moment_spread_deg=4.,reverse_prob=.2,switch_prob=0.,angular_update_deg=1.5,visual_spread_deg=.73)
        review = dict(selected=1,rows=[None,estimate])
        plan = dict(horizon=dict(selected=1),descent128=review)
        verify_hypotheses(plan,estimate)
        with self.assertRaises(AssertionError):
            verify_hypotheses(plan,dict(estimate,angular_mass=[.50,.25,.25]))
        with self.assertRaises(AssertionError):
            verify_hypotheses(plan,dict(estimate,reverse_prob=.21))
        with self.assertRaises(AssertionError):
            verify_hypotheses(plan,dict(estimate,visual_spread_deg=.4))
        review['selected'] = 0
        with self.assertRaises(ValueError):
            verify_hypotheses(plan,estimate)
