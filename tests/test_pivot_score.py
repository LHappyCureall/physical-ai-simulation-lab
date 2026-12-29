"""V136 physical, generated-command, closed-loop and portable-audit invariants."""
from copy import deepcopy
import unittest

from focus_lab import robot as parent
from focus_lab.score_trace import load, measure, physical, sensing
from pose_lab.audit import read
from unified_lab.arm_score import _scan

from pivot_lab import score_protocol as p, score_report


def actor():
    return dict(disabled=False, commands=[[.31,.01,.39,.014,.46]], parents=[[.31,.01,.39,.01,.46]],
                probabilities=[[.2,.3,.5]], distances=[.3], left_mm=[4.], indices=[1],
                eligible=2, shifts=2, screened=1)


def contact():
    a = actor()
    cmd = a['commands'][0]
    q = dict(first=cmd, body=0, feasible=True)
    d = dict(rows=[dict(blocked=False)]*2, selected=1, proposed=1)
    return dict(actor134=a, rejected_primary=None, review=[q, q.copy()], descent128=d, issued=cmd)


class TestThirdPush(unittest.TestCase):
    def test_parent_direction_and_shift(self):
        self.assertEqual(p.generated(actor()), [(.31,.01,.39,.014,.46)])
        for field, malformed in [('left_mm',[-4.]),('screened',0),('probabilities',[[.2,.2,.4]]),
                                  ('distances',[float('nan')]),('parents',[])]:
            with self.subTest(field), self.assertRaises(ValueError):
                p.generated(dict(actor(), **{field:malformed}))

    def test_supported_side_can_be_a_lower_probability_alternative_to_center(self):
        alt = dict(actor(), probabilities=[[.55,.20,.25]])
        self.assertEqual(len(p.generated(alt)), 1)
        for probs in ([.55,.25,.20],[.55,.22,.23]):
            with self.assertRaisesRegex(ValueError,'prediction'):
                p.generated(dict(alt, probabilities=[probs]))

    def test_verified_repeated_prefix_has_one_credit(self):
        results = p.offered(contact())
        self.assertEqual(results, [dict(verified=True, feasible=True, safe=True, proposed=True, issued=True)])
        s = contact()
        s['review'][0]['body'] = s['review'][1]['body'] = 1
        self.assertFalse(any(p.offered(s)[0].values()))

    def test_risk_rejection_and_withdrawal(self):
        s = contact()
        d = s['descent128']
        d.update(selected=None)
        a, = p.offered(s)
        self.assertTrue(a['proposed'])
        self.assertFalse(a['issued'])
        d.update(proposed=None)
        d['rows'][0]['blocked'] = True
        b, = p.offered(s)
        self.assertTrue(b['feasible'])
        self.assertFalse(b['safe'])

    def test_rescue_cannot_take_credit_for_actor(self):
        s = contact()
        s['rejected_primary'] = [dict(s['review'][0], feasible=False)]
        self.assertEqual(p.offered(s), [dict(verified=True, feasible=False, safe=False, proposed=False, issued=False)])
        s['rejected_primary'][0]['feasible'] = True
        with self.assertRaisesRegex(ValueError, 'rejected primary'):
            p.offered(s)

    def test_first_change_ignores_duration_and_later_unmatched_pushes(self):
        a = dict(actions=[[0.,0.,.1,0.,1.]]*3)
        b = dict(actions=[a['actions'][0],[0.,0.,.1,.001,.5]])
        self.assertIsNone(p.first_change(a,b))
        b['actions'][1][3] += 1.e-9
        self.assertEqual(p.first_change(a,b),2)

    def test_failure_axes_and_limits(self):
        for x, y, goal, peak, key in [(8.,6.,10.,20.,'pass'),(9.,12.,15.,3.,'lateral'),
                                      (-12.,9.,15.,7.,'short'),(12.,9.,15.,6.,'long'),
                                      (8.,6.,10.,20.0001,'drift')]:
            self.assertEqual(p.failure(dict(longitudinal_mm=x, transverse_mm=y,
                                            final_mm=goal, peak_mm=peak)), key)
        with self.assertRaisesRegex(ValueError, 'axes'):
            p.failure(dict(longitudinal_mm=1., transverse_mm=1., final_mm=0., peak_mm=0.))

    def test_modes_and_roster(self):
        from pivot_lab import robot
        for block, n, arms in (('gate',12,2), ('paired',108,2), ('ablate',12,5)):
            families, modes, generate = p.verify_schedule(robot,block)
            self.assertEqual(sum(len(generate(s)) for s in families), n)
            self.assertEqual(len(modes), arms)
        with self.assertRaisesRegex(ValueError, 'layout'):
            p.verify_cases(dict(layouts=108,cases=[]),'paired')

    def test_matches_live_forecast_for_each_dispatch(self):
        case = dict(split='east',case=4)
        step = dict(radius_reference_deg=25.,tail_reference_prob=.1,radius_deg=15.,tail_prob=.3)
        windows = [dict(case,windows=[dict(push=3,steps=[step])])]
        for m in ('v132', *p.CONTROLS):
            earlier = m in ('v132','nospin')
            warning = dict(radius_deg=25. if earlier else 15., tail_prob=.1 if earlier else .3)
            item = dict(searches=[dict(angular=warning,queue_length=1,stroke=2)])
            study = dict(cases=[dict(case,**{m:item})])
            self.assertEqual(p.compare_live(study,m,windows),1)
            warning['tail_prob'] += .001
            with self.assertRaisesRegex(ValueError,'angular'):
                p.compare_live(study,m,windows)


class TestRealPrefix(unittest.TestCase):
    """Archived V132 Low 012 includes a missed target during the third stroke."""
    @classmethod
    def setUpClass(cls):
        from pivot_lab import score
        src = parent.ROOT/'paired/low'
        meta = read(src/'manifest.json')
        z, log = load(src/'full-012', ('low',12,'full'))
        scan = _scan(src/'scan.npz', meta['scan_sha256'])
        physical(z,log,parent.protocol('paired')[2]('low')[12],meta,scan)
        log['mode'] = 'v132'
        row, across = measure(z,log['plans'])
        row.update(sensing(z,log,scan,score.select_servo))
        plans = log['plans']
        row.update(searches=[score.decision(z,k,q,scan[2],across,row['strokes'])
                             for k,q in enumerate(plans) if k and 'horizon' in q],
                   actions=z['actions'].tolist(), status=log['status'],
                   planning_ms=[q['planning_ms'] for q in plans])
        cls.row = row

    def test_original_fine_servo_and_burst_retained(self):
        p.validate_trial(self.row,'v132')
        fields = score_report.fields(self.row)
        self.assertEqual(fields['fine_frames'],0)
        self.assertEqual(fields['probe_frames_used'],3)
        self.assertTrue(fields['servo_poses_recovered'])
        self.assertEqual(fields['actor_commands'],0)
        self.assertEqual(p.policy([self.row])['issued'],0)

    def test_bad_increment_and_wrong_controller(self):
        row = deepcopy(self.row)
        row['servo'][0]['fine_left_mm'] += .1
        with self.assertRaisesRegex(ValueError,'adaptive'):
            p.validate_trial(row,'v132')
        with self.assertRaisesRegex(ValueError,'actor'):
            p.validate_trial(self.row,'full')

    def test_prefix_pairing_and_csv_outcome(self):
        x = dict(v132=self.row, full=deepcopy(self.row),split='low',case=12)
        pair, = p.pivot([x],p.BASELINE)['pairs']
        self.assertIsNone(pair['first_over_1mm'])
        self.assertEqual(pair['v132'],score_report.fields(self.row)['failure'])
        x['full']['probe']['sha256'] = 'f'*64
        with self.assertRaisesRegex(ValueError,'probe'):
            p.focus([x],p.BASELINE)

    def test_frame_and_timing_audit(self):
        row = deepcopy(self.row)
        row['servo'][0]['requested'] = not row['servo'][0]['requested']
        with self.assertRaisesRegex(ValueError,'camera'):
            p.validate_trial(row,'v132')
        row = deepcopy(self.row)
        row['planning_ms'][0] = 0.
        with self.assertRaises(ValueError):
            p.validate_trial(row,'v132')
