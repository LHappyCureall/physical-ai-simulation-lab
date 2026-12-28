"""V116 offline recount with the Python 3.10+ standard library."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from continual_lab.score_report import _require,discordant
from cycle_lab.score_protocol import impulse_review
from cycle_lab.score_report import check_rollout
from tandem_lab import score_report as previous
from tandem_lab.score_report import check_reference
from rescue_lab.score_report import fields as prior_fields
from .score_protocol import (DESIGN,INTERVENTIONS,TEST,clocks,deadline,early,release,changes,compare_live,generation,intervention,
    interventions,paired_generation,policy,recovery,reference_uncertainty,screening,stability,targets,tradeoff,tradeoffs,
    rotation_targets,uncertainty,verify_cases)


def timed(data,rows):
    """Verify the 80 ms deadline. Supply the legacy checker with its own temporary fields."""
    checked = deepcopy(data)
    for clock,times in clocks(checked,rows):
        _require(len(times)==clock['decisions'] and
                 all(clock[k]==x for k,x in deadline(times).items()),'80 ms clock')
        clock['at_least_100_ms'] = sum(t>=100. for t in times)
        clock['p95_under_100_ms'] = clock['p95_ms']<100. if times else None
    return checked


def cohort(rows,modes,data):
    """Generation and budget controls change the pool. Their ranker is the same as in full."""
    for m in modes:
        group = [r[m] for r in rows]
        _require(screening(group,m)==data[m]['screening'],'generated action counts and provenance')
        _require(recovery(group)==data[m]['recovery'],'primary rejections and issued recovery actions')
        _require(early(group)==data[m]['early'],'early decisions and selections')
        _require(release(group)==data[m]['release'],'lift feedback and crossing phases')
        previous.check(group,timed(data[m],group),policy(m))
    for a,b in combinations(modes,2):
        counts,p = discordant([r[a]['success'] for r in rows],[r[b]['success'] for r in rows])
        q = data['paired'][f'{a}_vs_{b}']
        delta = (counts['gained']-counts['lost'])/len(rows)
        _require(all(q[k]==v for k,v in counts.items()) and isclose(q['exact_mcnemar_p'],p)
                 and isclose(q['success']['improvement'],delta),'paired outcomes')
        if a=='v112':
            _require(q['interventions']==interventions(rows),'second-push changes')
            _require(q['generation']==paired_generation(rows),'generation vs. scoring effects')
        _require(tradeoffs(rows,a,b)==q['tradeoffs'],'joint changes')
        for field in data[a]['joint']['mean_mm']:
            diff = data[a]['joint']['mean_mm'][field]-data[b]['joint']['mean_mm'][field]
            _require(isclose(q[field]['improvement'],diff,abs_tol=1.e-10),'paired error change')


def fields(row):
    values = prior_fields(row)
    values.update(deadline(row['planning_ms']))
    for i in range(5):
        values[f'call{i+1}_ms'] = row['planning_ms'][i] if i<len(row['planning_ms']) else None
    values['first_breach_phase'] = (row['crossing'] or {}).get('phase')
    values['lift_frames'] = sum(f['lift'] for f in row['servo'])
    values['lift_changes'] = sum(f['lift'] and f['changed'] for f in row['servo'])
    calls = {s['stroke']+1:s.get('reserve',{}) for s in row['searches']}
    for k in range(1,6):
        p = row['strokes'][k-1] if k<=len(row['strokes']) else {}
        for field in ('through_push_mm','lift_mm','after_lift_mm'):
            values[f'push{k}_{field}'] = p.get(field)
        if k in (3,4):
            for field in ('active','offered','kept','selected'):
                values[f'push{k}_early_{field}'] = calls.get(k,{}).get(field)
            for field in ('success','shortfall_mm','progress_mm','urgency'):
                values[f'push{k}_reach_{field}'] = (calls.get(k,{}).get('reach') or {}).get(field)
    return values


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
                record.update(intervention(r),generator_outcome=generation(r['full']))
                record['joint_change'] = tradeoff(r['v112'],r['full'])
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
        print(f"{block:6s} {m:9s} {t['successes']}/{len(rows)} joint passes, {t['breaches']} drift {'breach' if t['breaches']==1 else 'breaches'}, "
              f"P95 {t['all_calls']['p95_ms']:.2f} ms")
    return output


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
            for k in ('v112','full','paired','impulse_review'):
                _require(summary[k]==study[k],k+' headline')
            _require(summary['targets']==targets(study['full'],study['v112']),'primary targets')
            print('Generated commands',study['full']['screening']['all'])
        for m in DESIGN[block][2]:
            q = forecasts[block][m]
            actual = check_rollout(study,m,q)
            _require(check_reference(study,m,q)==actual,'shared forecast windows')
            _require(uncertainty(q['cases'])==q['uncertainty'],'V115 coverage')
            _require(reference_uncertainty(q['cases'])==q['uncertainty_reference'],'V111 coverage')
            _require(compare_live(study,m,q['cases'])==q['online_estimates'],'online estimates')
            if block=='paired' and m=='full':
                _require(rotation_targets(q['all']['4'])==forecasts['targets'],'rotation target')
                print('Four-step forecast',actual,stability(q))
    _require(dict(totals)==replay['total'],'sensor replay totals')
    if csv:
        with csv.open('x',encoding='utf8',newline='') as f:
            writer = DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {totals['trials']} runs, {totals['decisions']} calls, "
          f"{totals['physics_ticks']} physics ticks and {totals['servo_updates']} servo frames.")


START = previous.START.replace('tandem_lab','reserve_lab').replace('V100','V116')
README = previous.README.replace('v100','v116').replace('V100','V116').replace('TANDEM_RESULTS','RESERVE_RESULTS')


def archive(root,dest):
    """Produce a deterministic zipapp from the checked reports and their source."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py':START.encode(),'README.md':README.encode(),'LICENSE':(repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n',b'\n')
    for name in ['rollout.json','inspect.html',*(f'scores/{k}.json' for k in (*TEST,'summary','replay'))]:
        files[name] = (root/name).read_bytes()
    for package in ('reserve','rescue','vector','tandem','lateral','relay','recovery','bound','stage','cycle','fork','clearance','budget','terminal','continual'):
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
