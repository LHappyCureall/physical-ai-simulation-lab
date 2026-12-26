"""Standalone V100 outcome, choice, and forecast recount. Python 3.10+."""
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
from lateral_lab import score_report as previous
from .score_protocol import (DESIGN,INTERVENTIONS,TEST,actual_return,changes,compare_live,inference,
    intervention,interventions,joint,opportunity,prices,reference_uncertainty,second,sensitivity,sideways,
    stability,targets,tradeoff,tradeoffs,uncertainty,verify_cases,world_active)


def check_command(s,r,m):
    """Reconstruct both winners and all fee removals, including skipped spin evaluations."""
    effect = changes(s)
    _require(s['deployed']==m,'policy identity')
    if not effect:
        return
    k,j,q = s['stroke'],s['selected_index'],s['fees']
    c = s['review'][j]['costs']
    _require(s['issued']==r['actions'][k] and q['side']==s['review'][j]['side'],'executed command')
    _require(q['total_m']==c['full'] and q['prior_m']==c['prior'],'both selected costs')
    _require((q['forecast'] is not None)==(k==1),'forecast timing')
    _require(all(isclose(c[a],v,abs_tol=1.e-12) for a,v in prices(c['base'],q,k).items()),'term removals')
    _require(isclose(c['base']+q['lateral_m']+q['world_m']+q['learn_m'],c['prior'],abs_tol=1.e-12),
             'prior cost')
    eligible = world_active(m,k,s['allowed'])
    skipped = q['world_skipped']
    valid = [f['costs'] for f in s['review'] if f['feasible']]
    def gap(key):
        a,b = sorted(x[key]-x['full']+x['noworld'] for x in valid)[:2]
        return b-a
    _require(skipped is (eligible and all(gap(t)>.00200000001 for t in ('prior','full','nojoint','nolearn'))),
             '2 mm shortcut')
    _require((q['radius_deg'] is not None)==(q['tail_prob'] is not None)==(eligible and not skipped),
             'confidence timing')
    for f in s['review']:
        x = f['costs']
        _require(isclose(x['prior'],x['nojoint']+x['nolearn']-x['full'],abs_tol=1.e-12),
                 'joint and value contributions')
        _require(x['nosecond']==x['base' if k==1 else 'full'],'second-push removal')
        _require(x[m]==x['full'],'ablated cost')
        _require(abs(x['full']-x['noworld'])<=.00100000001,'world fee bound')
        if skipped or not eligible:
            _require(x['full']==x['noworld'],'unavailable spin score')


def check(rows,summary,m):
    _require(len(rows)==summary['trials'],'trial count')
    _require(sum(t['success'] for t in rows)==summary['successes'],'joint successes')
    _require(sum(t['peak_mm']>20. for t in rows)==summary['breaches'],'drift breaches')
    for t in rows:
        _require(t['success']==(t['final_mm']<=10. and t['peak_mm']<=20.),'joint thresholds')
    for key,metric in [('joint',joint),('inference',inference),('lateral',sideways),
                       ('outcomes',previous.outcomes),('terminal',previous.terminal),
                       ('last_push',previous.last_push),('post_probe_contacts',previous.post_probe_contacts)]:
        _require(metric(rows)==summary[key],key)
    calls = [c for r in rows for c in call_types(r)]
    timing([ms for _,ms in calls],summary['all_calls'])
    for label in CALLS:
        timing([ms for kind,ms in calls if label==kind],summary['call_types'][label])
    searches = [s for r in rows for s in r['searches']]
    timing([s['planning_ms'] for s in searches],summary['search'])
    for k in range(2,6):
        timing([s['planning_ms'] for s in searches if s['stroke']==k-1],
               summary['work']['by_push'][str(k)]['search'])
    _require(not any(t['fallback'] for t in rows),'forbidden retry')
    if m=='v46':
        _require(not any('review' in s or s['side_proposed'] for s in searches),'unchanged baseline')
        return
    _require(sensitivity(rows)==summary['rerank']['overall'],'local changes')
    for k in range(2,6):
        _require(sensitivity(rows,k)==summary['rerank']['by_push'][str(k)],'changes per push')
    for row in rows:
        for s in row['searches']:
            check_command(s,row,m)


def cohort(rows,modes,data):
    for m in modes:
        check([r[m] for r in rows],data[m],m)
    for a,b in combinations(modes,2):
        counts,p = discordant([r[a]['success'] for r in rows],[r[b]['success'] for r in rows])
        q = data['paired'][f'{a}_vs_{b}']
        delta = (counts['gained']-counts['lost'])/len(rows)
        _require(all(q[k]==v for k,v in counts.items()) and isclose(q['exact_mcnemar_p'],p)
                 and isclose(q['success']['improvement'],delta),'paired outcomes')
        if a=='v46':
            _require(q['interventions']==interventions(rows),'second-push contrasts')
        _require(tradeoffs(rows,a,b)==q['tradeoffs'],'joint changes')
        for field in data[a]['joint']['mean_mm']:
            diff = data[a]['joint']['mean_mm'][field]-data[b]['joint']['mean_mm'][field]
            _require(isclose(q[field]['improvement'],diff,abs_tol=1.e-10),'paired error change')


def fields(row):
    s = second(row)
    fees = s.get('fees',{}) if s else {}
    result = previous.fields(row)
    result.update({'second_'+k:v for k,v in opportunity(s).items()})
    result.update(longitudinal_mm=row['longitudinal_mm'],second_body=s['body'] if s else None,
                  actual_return=actual_return(row) if s else None)
    for k in ('joint_m','value_m','geometry_m','spill_m','world_m','radius_deg','tail_prob','world_skipped'):
        result['push2_'+k] = fees.get(k)
    for j,k in enumerate(('pass_probability','longitudinal_mm','lateral_mm','peak_mm','return')):
        result['forecast_'+k] = fees['forecast'][j] if fees else None
    return result


def block_report(block,data,totals,logs=None):
    verify_cases(data,block)
    families,_,modes = DESIGN[block]
    rows = data['cases']
    _require(impulse_review(rows,modes)==data['impulse_review'],'opening impulses')
    cohort(rows,modes,data)
    output = []
    for family in families:
        items = [r for r in rows if r['split']==family]
        cohort(items,modes,data['cohorts'][family])
        local = Counter()
        for r in items:
            record = dict(family=family,case=r['case'])
            for m in modes:
                row = r[m]
                local.update(trials=1,strokes=len(row['strokes']),physics_ticks=row['physics_ticks'],
                             decisions=len(row['planning_ms']),servo_updates=len(row['servo']))
                if block=='paired':
                    record.update({m+'_'+k:v for k,v in fields(row).items()})
            if block=='paired':
                record.update(intervention(r))
                record['joint_change'] = tradeoff(r['v46'],r['full'])
                effects = {s['stroke']+1:changes(s) for s in r['full']['searches']}
                for k in range(2,6):
                    for t in INTERVENTIONS[:-1]:
                        record[f'push{k}_{t}_changed'] = effects[k][t]['command'] if effects.get(k) else None
                output.append(record)
        totals.update(local)
        if logs is not None:
            entry = logs[f'{block}/{family}']
            _require(entry['manifest_available'] and all(entry[k]==v for k,v in local.items()),'replay counts')
    for m in modes:
        t = data[m]
        print(f"{block:6s} {m:9s} {t['successes']}/{len(rows)} joint passes, {t['breaches']} breaches, "
              f"P95 {t['all_calls']['p95_ms']:.2f} ms")
    return output


def check_reference(study,m,q):
    """V95 contributes three errors plus two uncertainty fields per step."""
    def replace(t):
        return dict(t,yaw_before_deg=t['yaw_reference_deg'],rotation_before_deg=t['rotation_reference_deg'],
                    xy_before_mm=t['xy_reference_mm'])
    cases = [dict(r,windows=[dict(w,steps=[replace(t) for t in w['steps']]) for w in r['windows']])
             for r in q['cases']]
    return check_rollout(study,m,dict(q['reference'],cases=cases,matching_prefix=q['matching_prefix']))


def report(root,csv=None):
    def load(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())
    totals = Counter()
    summary,replay = load('summary'),load('replay')
    _require(set(replay['blocks'])=={f'{b}/{s}' for b in TEST for s in DESIGN[b][0]},'replay roster')
    forecasts = json.loads((root/'rollout.json').read_bytes())
    for block in TEST:
        study = load(block)
        result = block_report(block,study,totals,replay['blocks'])
        if block=='paired':
            rows = result
            for k in ('v46','full','paired','impulse_review'):
                _require(summary[k]==study[k],k+' headline')
            _require(summary['targets']==targets(study['full'],study['v46']),'primary targets')
            print('Second command',study['full']['rerank']['by_push']['2']['changed']['base'])
        for m in DESIGN[block][2]:
            if m=='v46':
                continue
            q = forecasts[block][m]
            actual = check_rollout(study,m,q)
            _require(check_reference(study,m,q)==actual,'shared forecast windows')
            _require(uncertainty(q['cases'])==q['uncertainty'],'V98 coverage')
            _require(reference_uncertainty(q['cases'])==q['uncertainty_reference'],'V95 coverage')
            _require(compare_live(study,m,q['cases'])==q['online_estimates'],'online estimates')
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


START = previous.START.replace('lateral_lab','tandem_lab').replace('V96','V100')
README = previous.README.replace('v96','v100').replace('V96','V100').replace('LATERAL_RESULTS','TANDEM_RESULTS')


def archive(root,dest):
    """Produce a deterministic zipapp from the checked reports and their source."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py':START.encode(),'README.md':README.encode(),'LICENSE':(repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n',b'\n')
    for name in ['rollout.json','inspect.html',*(f'scores/{k}.json' for k in (*TEST,'summary','replay'))]:
        files[name] = (root/name).read_bytes()
    for package in ('tandem','lateral','relay','recovery','bound','stage','cycle','fork','clearance','budget','terminal','continual'):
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
