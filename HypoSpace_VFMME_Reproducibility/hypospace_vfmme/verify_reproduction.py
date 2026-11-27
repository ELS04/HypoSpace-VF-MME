"""Check frozen source/data, optional upstream checkout, and trace accounting.
No network/API calls. Reference manifest from the original standard experiment.
"""
import argparse, hashlib, json, math, subprocess, zipfile
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(cond, msg):
    if not cond: raise RuntimeError(msg)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',default=None,help='Require pinned commit and compare uploaded Boolean source')
    p.add_argument('--archive',type=Path,help='Read-only completed reference or reproduced standard archive')
    p.add_argument('--progress',type=Path,help='Count saved draws in live standard/pilot output directory')
    a=p.parse_args(); ref=json.loads((ROOT/'provenance/original_manifest.json').read_text(encoding='utf-8'))
    for f,h in ref['code_hashes'].items():check(sha(ROOT/f)==h,'Code hash mismatch: '+f)
    for t,h in ref['dataset_hashes'].items():check(sha(ROOT/'data'/f'{t}.json')==h,'Dataset hash mismatch: '+t)
    print('PASS: 10 frozen source hashes + 3 original dataset hashes')
    if a.upstream:
        up=Path(a.upstream); rev=subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()
        check(rev==ref['upstream_revision'],f'Upstream revision mismatch: {rev}')
        clean=subprocess.check_output(['git','-C',str(up),'status','--porcelain','--untracked-files=no'],text=True).strip()
        check(not clean,'Tracked upstream files modified; use a clean checkout')
        expected=json.loads((ROOT/'provenance/boolean_source_sha256_lf.json').read_text())
        for f,h in expected.items():
            actual=hashlib.sha256((up/'boolean'/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            check(actual==h,'Boolean source mismatch (LF normalized): '+f)
        for f in ('causal/run_causal_benchmark.py','3d/run_3d_benchmark.py'):check((up/f).is_file(),'Missing '+f)
        print('PASS: pinned upstream commit, tracked files clean, Boolean source match')
    if a.progress:
        root=a.progress; check(root.is_dir(),f'Output not found: {root}')
        m=json.loads((root/'manifest.json').read_text(encoding='utf-8')); total=m['max_planned_calls']; done=0
        for s in m['stages']:
            n=0; bad=0
            for f in (root/s['name']/'traces').glob('*.json'):
                try:n+=len(json.loads(f.read_text(encoding='utf-8'))['rows'])
                except (OSError,ValueError,KeyError):bad+=1
            cap=s['n']*len(s['seeds'])*len(s['methods'])*s['budget']; done+=n
            print(f'{s["name"]}: {n}/{cap} saved draws; unreadable files={bad}')
        print(f'Saved: {done}/{total} ({100*done/total:.2f}%), remaining {total-done}')
        if (root/'progress.json').exists():print((root/'progress.json').read_text(encoding='utf-8'))
    if a.archive:
        with zipfile.ZipFile(a.archive) as z:
            names={n.replace('\\','/'):n for n in z.namelist()}; manifests=[n for n in names if n.endswith('/manifest.json') or n=='manifest.json']; check(len(manifests)==1,'Expected one manifest')
            prefix=manifests[0][:-len('manifest.json')]
            def load(name):return json.loads(z.read(names[prefix+name]))
            m=load('manifest.json'); check(m['profile']=='standard','Expected standard profile'); check(m['dataset_hashes']==ref['dataset_hashes'],'Archive dataset hashes differ'); check(m['code_hashes']==ref['code_hashes'],'Archive core code hashes differ'); check(m['upstream_revision']==ref['upstream_revision'],'Archive revision differs')
            for k in ('stages','instance_seed','model','thinking','temperature','max_tokens','warmup','stop_mode','stop_threshold','stop_patience','stop_min_per_arm','stop_beta'):check(m[k]==ref[k],'Archive config differs: '+k)
            original_indices=json.loads((ROOT/'provenance/original_indices.json').read_text())
            total=0; tokens=0; n_runs=0
            for s in m['stages']:
                stage=s['name']; rows=load(stage+'/results.json'); indices=load('audit/'+stage+'.json')['indices']; check(indices==original_indices[stage],'Selected indices differ: '+stage); expected={(i,seed,method) for i in indices for seed in s['seeds'] for method in s['methods']}; check(len(rows)==len(expected) and {(r['instance_index'],r['seed'],r['method']) for r in rows}==expected,'Missing/duplicate runs: '+stage)
                groups=defaultdict(list)
                for r in rows:
                    t=load(f'{stage}/traces/{s["task"]}_{r["instance_index"]}_{r["seed"]}_{r["method"]}.json'); draws=t['rows']; n=len(draws)
                    check(n==r['n_generated']==s['budget'],'Draw count mismatch'); check([d['step'] for d in draws]==list(range(1,n+1)),'Step sequence mismatch'); check(len(r['curve'])==n and math.isclose(r['curve'][-1],r['recovery']),'RR curve mismatch'); check(math.isclose(sum(bool(d['valid']) for d in draws)/n,r['validity']),'VR mismatch'); check(sum(d['usage']['total_tokens'] for d in draws)==r['total_tokens'],'Token total mismatch'); check(sum(r['allocation'].values())==n,'Allocation mismatch')
                    total+=n;tokens+=r['total_tokens'];n_runs+=1;groups[r['method']].append(r['recovery'])
                print(stage,'runs',len(rows),'mean RR',{k:round(sum(v)/len(v),6) for k,v in groups.items()})
            check(total==m['max_planned_calls'],'Archive total draw mismatch'); check(load('progress.json')['state']=='complete','Archive not complete')
            print(f'PASS: {n_runs} runs; {total} saved draws; {tokens} total tokens; report={load("validation_report.json")["status"]}')
if __name__=='__main__':main()
