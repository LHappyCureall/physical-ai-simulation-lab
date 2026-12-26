"""Portable recount of 108 pairs and 60 controls. Python 3.10+ standard library."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from continual_lab.score_report import _require, discordant
from cycle_lab.score_protocol import CALLS, call_types, impulse_review
from cycle_lab.score_report import check_rollout, timing
from .score_protocol import (DESIGN, INTERVENTIONS, TERMS, TEST, changes,
                             intervention, interventions, last_push, outcomes, post_probe_contacts,
                             sideways, uncertainty, sensitivity, shared_pending, stability, targets,
                             matched_offset, offset, compare_live,
                             terminal, verify_cases)


def check(rows,summary,mode):
    _require(len(rows)==summary['trials'],'trial count')
    _require(sum(t['success'] for t in rows)==summary['successes'],'joint passes')
    _require(sum(t['peak_mm']>20. for t in rows)==summary['breaches'],'drift breaches')
    for key,measure in (('outcomes',outcomes),('terminal',terminal),('last_push',last_push),
                        ('post_probe_contacts',post_probe_contacts),('lateral',sideways)):
        _require(measure(rows)==summary[key],key)
    calls = [pair for t in rows for pair in call_types(t)]
    timing([ms for _,ms in calls],summary['all_calls'])
    for label in CALLS:
        timing([ms for kind,ms in calls if label==kind],summary['call_types'][label])
    searches = [s for r in rows for s in r['searches']]
    timing([s['planning_ms'] for s in searches],summary['search'])
    work = summary['work']
    _require(sum(s['solver']['ticks'] for s in searches)
             ==work['overall']['rollout_ticks'],'solver ticks')
    for k in range(2,6):
        timing([s['planning_ms'] for s in searches if s['stroke']==k-1],
               work['by_push'][str(k)]['search'])
    _require(not any(t['fallback'] for t in rows),'forbidden retry')
    if mode in ('v46','noside'):
        _require(not summary['lateral']['offered'],'extra side proposals')
    if mode=='v46':
        _require(not any('review' in s for s in searches),'frozen baseline')
        return
    _require(sensitivity(rows)==summary['rerank']['overall'],'deployed command changes')
    for k in range(2,6):
        _require(sensitivity(rows,k)==summary['rerank']['by_push'][str(k)],'ranking per push')
    for row in rows:
        for s in row['searches']:
            k = s['stroke']
            _require(s['deployed']==mode,'policy identity')
            if not s['queue_length']:
                continue
            _require(s['issued']==row['actions'][k],'issued action')
            _require(s['fees']['side']==s['review'][s['selected_index']]['side'],'side command')
            for f in s['review']:
                c = f['costs']
                _require(isclose(sum(c[m] for m in TERMS)-(len(TERMS)-1)*c['full'],c['base'],abs_tol=1.e-12),
                         'sum of candidate fees')
                if mode in TERMS:
                    _require(c[mode]==c['full'],'disabled cost in candidate')
            fees = s['fees']
            costs = s['review'][s['selected_index']]['costs']
            _require(fees['total_m']==costs['full'],'chosen cost')
            for variant,term in TERMS.items():
                _require(isclose(costs[variant],costs['full']-fees[term],abs_tol=1.e-12),variant)
                if mode==variant:
                    _require(fees[term]==0.,'disabled term')
            _require(not fees['side'] or (k>=2 and s['side_proposed']>0),'unsourced side command')
            if k==1:
                _require(not any(fees[t] for t in TERMS.values()),'modified second push')


def paired(rows,modes,data):
    for a,b in combinations(modes,2):
        counts,p = discordant([c[a]['success'] for c in rows],[c[b]['success'] for c in rows])
        q = data['paired'][f'{a}_vs_{b}']
        delta = (counts['gained']-counts['lost'])/len(rows)
        _require(all(q[k]==v for k,v in counts.items()) and isclose(q['exact_mcnemar_p'],p)
                 and isclose(q['success']['improvement'],delta),'paired outcomes')
        if (a,b)==('v46','full'):
            _require(q['interventions']==interventions(rows),'intervention timing')
        _require(q['both_pending']==shared_pending(rows,a,b),'common pending states')
        matched = matched_offset(rows,a,b)
        _require(q['common_offset']==matched,'common lateral states')
        if matched['layouts']:
            for k in ('by_third_mm','by_end_mm','passed','breach'):
                unit = 1 if k.endswith('_mm') else matched['layouts']
                delta = (matched[b][k]-matched[a][k])/unit
                _require(isclose(delta,q['offset_effect'][k]['difference'],abs_tol=1.e-10),
                         'matched lateral difference')


def fields(row):
    event = row['crossing'] or {}
    searches = {s['stroke']:s for s in row['searches']}
    data = {k:row[k] for k in ('success','final_mm','peak_mm','status','shortfall_mm')}
    for k in range(5):
        data[f'push{k+1}_transverse_mm'] = (row['strokes'][k]['transverse_mm']
                                              if k<len(row['strokes']) else None)
    data.update(safe_lateral_after_two=offset(row),strokes=len(row['strokes']),first_breach_push=event.get('push'),
                first_breach_tick=event.get('tick'),after_four_mm=row['after']['4']['miss_mm'],
                side_proposals=sum(s['side_proposed'] for s in row['searches']))
    for j in range(2,5):
        fees = searches.get(j,{}).get('fees',{})
        for tag in ('side','lateral_mm','return_value','radius_deg','tail_prob'):
            data[f'push{j+1}_{tag}'] = fees.get(tag)
    return data


def block_report(block,data,totals):
    verify_cases(data,block)
    rows = data['cases']
    families,_,modes = DESIGN[block]
    _require(impulse_review(rows,modes)==data['impulse_review'],'opening-impulse check')
    paired(rows,modes,data)
    for family in families:
        paired([r for r in rows if r['split']==family],modes,data['cohorts'][family])
    output = [dict(family=r['split'],case=r['case']) for r in rows]
    if 'v46' in modes:
        for record,row in zip(output,rows,strict=True):
            record.update(intervention(row))
    for mode in modes:
        stats = data[mode]
        trials = [r[mode] for r in rows]
        check(trials,stats,mode)
        for s in families:
            check([r[mode] for r in rows if r['split']==s],data['cohorts'][s][mode],mode)
        for record,r in zip(output,trials,strict=True):
            totals.update(trials=1,strokes=len(r['strokes']),physics_ticks=r['physics_ticks'],
                          decisions=len(r['planning_ms']),servo_updates=len(r['servo']))
            record.update({mode+'_'+k:v for k,v in fields(r).items()})
            if block=='paired' and mode=='full':
                searches = {s['stroke']+1:changes(s) for s in r['searches']}
                for k in range(2,6):
                    for term in INTERVENTIONS[:-1]:
                        record[f'push{k}_{term}_changed'] = (searches[k][term]['command']
                                                            if searches.get(k) else None)
        clock = stats['all_calls']
        if block=='paired':
            misses = [t for t in trials if len(t['strokes'])==5 and t['peak_mm']<=20. and not t['success']]
            side = [sum(abs(t['strokes'][k]['transverse_mm'])>10. for t in misses) for k in range(5)]
            _require(len(misses)==stats['outcomes']['counts']['clean_budget']
                     and side[-1]==sum(r['abs_transverse_mm']>10. for r in misses),'lateral misses')
            print(f"{mode} safe five-push misses {len(misses)}, lateral error >10 mm by push {side}, "
                  f"final shortfall >10 mm on {sum(r['shortfall_mm']>10. for r in misses)}")
        print(f"{block:6s} {mode:9s} {stats['successes']}/{len(rows)} joint passes, "
              f"{stats['breaches']} breaches, {clock['decisions']} calls, P95 {clock['p95_ms']:.2f} ms")
    return output


def check_reference(study,mode,data):
    """Verify the V90 matched comparison from the individual windows."""
    def substitute(step):
        fields = {k.replace('_reference_','_before_'):v for k,v in step.items() if '_reference_' in k}
        _require(len(fields)==3,'V90 window')
        return dict(step,**fields)
    records = [dict(c,windows=[dict(w,steps=[substitute(t) for t in w['steps']]) for w in c['windows']])
               for c in data['cases']]
    old = dict(data['reference'],cases=records,matching_prefix=data['matching_prefix'])
    return check_rollout(study,mode,old)


def check_coverage(block,rows,logs):
    """A pooled replay count alone would allow one family to mask a missing trial in another."""
    families,_,modes = DESIGN[block]
    for family in families:
        group = [row[m] for row in rows if row['split']==family for m in modes]
        expected = dict(trials=len(group),strokes=sum(len(r['strokes']) for r in group),
                        decisions=sum(len(r['planning_ms']) for r in group),
                        physics_ticks=sum(r['physics_ticks'] for r in group),
                        servo_updates=sum(len(r['servo']) for r in group))
        log = logs[f'{block}/{family}']
        _require(log['manifest_available'] and all(log[k]==v for k,v in expected.items()),
                 f'{block}/{family} replay counts')


def report(root,csv=None):
    def load(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())
    totals = Counter()
    summary = load('summary')
    replay = load('replay')
    _require(set(replay['blocks'])=={f'{b}/{s}' for b in TEST for s in DESIGN[b][0]},'replay roster')
    forecasts = json.loads((root/'rollout.json').read_bytes())
    for block in TEST:
        study = load(block)
        result = block_report(block,study,totals)
        check_coverage(block,study['cases'],replay['blocks'])
        if block=='paired':
            rows = result
            for k in ('v46','full','paired','impulse_review'):
                _require(summary[k]==study[k],k+' headline')
            _require(summary['targets']==targets(study['full'],study['v46']),'primary targets')
        for m in DESIGN[block][2]:
            if m=='v46':
                continue
            q = forecasts[block][m]
            actual = check_rollout(study,m,q)
            _require(check_reference(study,m,q)==actual,'shared forecast windows')
            _require(uncertainty(q['cases'])==q['uncertainty'],'calibration and coverage')
            _require(compare_live(study,m,q['cases'])==q['online_estimates'],'live estimates')
            if block=='paired':
                _require(actual==forecasts['targets'],'rotation target')
                print('Four-step forecast',actual,stability(q))
    _require(dict(totals)==replay['total'],'sensor replay totals')
    if csv:
        with csv.open('x',encoding='utf8',newline='') as f:
            writer = DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {totals['trials']} runs, {totals['decisions']} calls, "
          f"{totals['physics_ticks']} physics ticks and {totals['servo_updates']} servo frames.")


START = """from argparse import ArgumentParser
from pathlib import Path
import sys
import zipfile
from lateral_lab.score_report import report

cli = ArgumentParser(description='Audit the V96 release and optionally export the 108 matched rows.')
cli.add_argument('--csv',type=Path)
with zipfile.ZipFile(sys.argv[0]) as bundle:
    report(zipfile.Path(bundle),cli.parse_args().csv)
"""
README = """# V96 offline review

Use Python 3.10 or newer. Run python -S v96-review.zip or append --csv pairs.csv
for a new output file. Extract inspect.html to step through the matched trials.

This bundle recounts 108 pairs and 60 ablations from the released score tables.
The forecast review recomputes the means and the window counts. Interval
estimation, RGB-D registration, physics and action replay require the full
checkout. Qualification and training are separate from these 276 executions.

Read https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/LATERAL_RESULTS.md
for the protocol. The code license and the terms for the released research
data are separate. See LICENSE and docs/REUSE.md in this bundle.
"""


def archive(root,dest):
    """Produce a deterministic zipapp from the checked reports and their source."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py':START.encode(),'README.md':README.encode(),'LICENSE':(repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n',b'\n')
    for name in ['rollout.json','inspect.html',*(f'scores/{k}.json' for k in (*TEST,'summary','replay'))]:
        files[name] = (root/name).read_bytes()
    for package in ('lateral','relay','recovery','bound','stage','cycle','fork','clearance','budget','terminal','continual'):
        folder = package+'_lab/'
        files[folder+'__init__.py'] = b''
        for source in ('score_protocol.py','score_report.py'):
            if source=='score_report.py' and package in ('relay','recovery','bound','stage'):
                continue
            path = repo/folder/source
            if path.is_file():
                files[folder+source] = path.read_bytes().replace(b'\r\n',b'\n')
    with ZipFile(dest,'w') as bundle:
        for name,data in sorted(files.items()):
            entry = ZipInfo(name,date_time=(1980,1,1,0,0,0))
            entry.external_attr = 0o644 << 16
            bundle.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=9)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--archive',type=Path)
    args = parser.parse_args()
    if args.archive:
        if args.csv:
            parser.error('Use --csv or --archive separately')
        archive(args.root,args.archive)
    else:
        report(args.root,args.csv)
