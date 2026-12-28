"""V112 offline recount with the Python 3.10+ standard library."""
from argparse import ArgumentParser
from collections import Counter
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
from .score_protocol import (DESIGN,INTERVENTIONS,TEST,changes,compare_live,generation,intervention,
    interventions,paired_generation,policy,recovery,reference_uncertainty,screening,stability,targets,tradeoff,tradeoffs,
    uncertainty,verify_cases)


def cohort(rows,modes,data):
    """Generation and budget controls change the pool. Their ranker is the same as in full."""
    for m in modes:
        group = [r[m] for r in rows]
        _require(screening(group,m)==data[m]['screening'],'generated action counts and provenance')
        _require(recovery(group)==data[m]['recovery'],'primary rejections and issued recovery actions')
        previous.check(group,data[m],policy(m))
    for a,b in combinations(modes,2):
        counts,p = discordant([r[a]['success'] for r in rows],[r[b]['success'] for r in rows])
        q = data['paired'][f'{a}_vs_{b}']
        delta = (counts['gained']-counts['lost'])/len(rows)
        _require(all(q[k]==v for k,v in counts.items()) and isclose(q['exact_mcnemar_p'],p)
                 and isclose(q['success']['improvement'],delta),'paired outcomes')
        if a=='v46':
            _require(q['interventions']==interventions(rows),'second-push changes')
            _require(q['generation']==paired_generation(rows),'generation vs. scoring effects')
        _require(tradeoffs(rows,a,b)==q['tradeoffs'],'joint changes')
        for field in data[a]['joint']['mean_mm']:
            diff = data[a]['joint']['mean_mm'][field]-data[b]['joint']['mean_mm'][field]
            _require(isclose(q[field]['improvement'],diff,abs_tol=1.e-10),'paired error change')


def fields(row):
    values = previous.fields(row)
    values['stop_reason'] = row['stop_reason']
    values['search_rejected'] = any(not s['queue_length'] for s in row['searches'])
    by_push = {q['stroke']+1:q.get('vector',{}) for q in row['searches']}
    for k in range(2,6):
        decision = next((s for s in row['searches'] if s['stroke']==k-1),{})
        retry = decision.get('rescue')
        values[f'push{k}_retry'] = bool(retry)
        values[f'push{k}_retry_issued'] = retry['success'] if retry else None
        for key in ('source','radius_deg','tail_prob'):
            values[f'push{k}_warning_{key}'] = (decision.get('angular') or {}).get(key)
        for name in ('support','cutoff','fallback','cautious','generated','kept','selected',
                     'device','cap','candidates','retained','hypotheses','uncertain'):
            values[f'push{k}_{name}'] = by_push.get(k,{}).get(name)
    neighbors = [q for q in by_push.get(2,{}).get('proposals',[]) if q['body']!=0]
    values['push2_neighbor_proposals'] = len(neighbors)
    values['push2_neighbor_kept'] = sum(q['kept'] for q in neighbors)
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
            for k in ('v46','full','paired','impulse_review'):
                _require(summary[k]==study[k],k+' headline')
            _require(summary['targets']==targets(study['full'],study['v46']),'primary targets')
            print('Generated commands',study['full']['screening']['all'])
        for m in DESIGN[block][2]:
            if m=='v46':
                continue
            q = forecasts[block][m]
            actual = check_rollout(study,m,q)
            _require(check_reference(study,m,q)==actual,'shared forecast windows')
            _require(uncertainty(q['cases'])==q['uncertainty'],'V111 coverage')
            _require(reference_uncertainty(q['cases'])==q['uncertainty_reference'],'V106 coverage')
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


START = previous.START.replace('tandem_lab','rescue_lab').replace('V100','V112')
README = previous.README.replace('v100','v112').replace('V100','V112').replace('TANDEM_RESULTS','RESCUE_RESULTS')


def archive(root,dest):
    """Produce a deterministic zipapp from the checked reports and their source."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py':START.encode(),'README.md':README.encode(),'LICENSE':(repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n',b'\n')
    for name in ['rollout.json','inspect.html',*(f'scores/{k}.json' for k in (*TEST,'summary','replay'))]:
        files[name] = (root/name).read_bytes()
    for package in ('rescue','vector','tandem','lateral','relay','recovery','bound','stage','cycle','fork','clearance','budget','terminal','continual'):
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
