"""V168. Match retrieved uncertainty and rotation to each issued decision."""
from unittest import TestCase


class MemoryAudit(TestCase):
    def test_verify_preflight_and_camera_flags(self):
        from carry_lab.spin_rollout import verify_hypotheses
        live = dict(angular_mass=[.25, .25, .50], angular_peak=[-.20, .01, .30],
                    angular_yaw_deg=[-2., 0., 8.], momentum_mean=.1025, momentum_sd=.2,
                    moment_spread_deg=4., reverse_prob=.2, switch_prob=0., angular_update_deg=1.5,
                    memory_risk=.75, memory_support=.7, memory_shift_deg=-4.,
                    visual_spread_deg=.73, refresh_requested=True, refresh_score=.73)
        plan = dict(horizon=dict(selected=1), descent128=dict(selected=1, rows=[None, live]))
        events = [dict(refresh_requested=True, extra_frame=x) for x in (False, True, False)]
        self.assertEqual(verify_hypotheses(plan, live, events), 1)
        with self.assertRaises(AssertionError):
            verify_hypotheses(plan, dict(live, refresh_score=.55), events)
        with self.assertRaises(ValueError):
            verify_hypotheses(plan, dict(live, refresh_requested=False), events)
        for k in ('memory_risk','memory_support','memory_shift_deg'):
            with self.assertRaises(AssertionError):
                verify_hypotheses(plan, dict(live, **{k:live[k]+.001}), events)
        events[1]['refresh_requested'] = False
        with self.assertRaises(ValueError):
            verify_hypotheses(plan, live, events)

    def test_duplicate_layout_rejected(self):
        from carry_lab.spin_rollout import verify_cases
        study = dict(cases=[dict(split=s, case=i, v148={}, full={})
                            for s in ('low', 'high', 'west', 'east') for i in range(27)])
        verify_cases(study)
        study['cases'][-1] = study['cases'][0]
        with self.assertRaises(ValueError):
            verify_cases(study)
