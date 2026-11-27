"""Serial HypoSpace validation, frozen V2.1 controller. Windows/Linux, no parallel calls."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from run_api import atomic_json, hash_file, git_revision

PROFILES={
    'pilot':dict(main_n=2,main_seeds=[43],main_budget=36,stop_n=2,stop_seeds=[43],stop_budget=192,transfer_n=2,transfer_seeds=[43],transfer_budget=24,sim_seeds=20),
    'standard':dict(main_n=10,main_seeds=[43,44,45],main_budget=48,stop_n=6,stop_seeds=[43,44],stop_budget=192,transfer_n=5,transfer_seeds=[43,44],transfer_budget=48,sim_seeds=80),
}
FILES=('run_api.py','scheduler.py','stopping.py','official.py','api_client.py','calibrate.py','simulate.py','analyze_api.py','audit_scoring.py','serial_metrics.py','validate_serial.py')

def stages(profile):
    p=PROFILES[profile]
    return [dict(name='01_boolean',task='boolean',n=p['main_n'],seeds=p['main_seeds'],budget=p['main_budget'],methods=['plain','memory','structure_uniform','structure_good_ucb','structure_vfmme'],exclude=[55,66],target='structure_vfmme'),
            dict(name='03_stopping',task='boolean',n=p['stop_n'],seeds=p['stop_seeds'],budget=p['stop_budget'],methods=['structure_vfmme'],exclude=[55,66],target=None),
            *[dict(name=name,task=task,n=p['transfer_n'],seeds=p['transfer_seeds'],budget=p['transfer_budget'],methods=['plain','uniform','good_ucb','vfmme'],exclude=[],target='vfmme') for name,task in [('04_causal','causal'),('05_voxel','3d')]]]

def calls(s):return s['n']*len(s['seeds'])*s['budget']*len(s['methods'])
def invoke(args):
    cmd=[sys.executable,'-u',*map(str,args)];print('\n>>>',subprocess.list2cmdline(cmd),flush=True);subprocess.run(cmd,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=PROFILES,default='pilot');p.add_argument('--out',type=Path,required=True);p.add_argument('--model',default='deepseek-flash');p.add_argument('--base-url',default='https://api.deepseek.com');p.add_argument('--key-env',default='OPENAI_API_KEY');p.add_argument('--upstream',default='upstream');p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--instance-seed',type=int,default=33550337);p.add_argument('--max-calls',type=int,default=15000);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--audit-only',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parent
    if Path.cwd().resolve()!=root:p.error('Run from project root (directory containing run_api.py)')
    plan=stages(a.profile);total=sum(calls(s) for s in plan)
    for s in plan:print(f'{s["name"]}: {s["n"]} instances x {len(s["seeds"])} seeds x {len(s["methods"])} methods x {s["budget"]} draws = {calls(s)}')
    print(f'API request cap: {total}; calibration and stopping ablation replay consume 0 additional calls.',flush=True)
    if total>a.max_calls:p.error('Plan exceeds --max-calls; explicitly raise cap to proceed')
    if a.dry_run:return
    if not a.audit_only and not os.environ.get(a.key_env):p.error(f'Set {a.key_env} before API runs')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    ds={t:a.data_dir/f'{t}.json' for t in ('boolean','causal','3d')}
    manifest=dict(profile=a.profile,stages=plan,model=a.model,base_url=a.base_url,key_env=a.key_env,upstream=str(Path(a.upstream).resolve()),upstream_revision=git_revision(a.upstream),dataset_hashes={t:hash_file(v) for t,v in ds.items()},instance_seed=a.instance_seed,code_hashes={f:hash_file(root/f) for f in FILES},max_planned_calls=total,thinking='disabled',temperature=1.,max_tokens=512,warmup=1,stop_mode='fixed',stop_threshold=.1,stop_patience=30,stop_min_per_arm=10,stop_beta=.1)
    mf=out/'manifest.json'
    if mf.exists():
        if json.loads(mf.read_text(encoding='utf-8'))!=manifest:raise RuntimeError('Manifest changed. Use original options/code or a new output directory.')
        if not a.resume and not a.audit_only:raise RuntimeError('Output already exists; use --resume')
    else:atomic_json(mf,manifest)
    audit_status={}
    for s in plan:
        aud=out/'audit'/f'{s["name"]}.json'
        common=['--task',s['task'],'--dataset',ds[s['task']],'--upstream',a.upstream,'--instances',s['n'],'--instance-seed',a.instance_seed,'--exclude-indices',*s['exclude']]
        invoke(['audit_scoring.py',*common,'--out',aud]);audit_status[s['name']]=json.loads(aud.read_text(encoding='utf-8'))['status']
    if a.audit_only:return
    # REVIEW is diagnostic, not a reason to silently redefine the benchmark.
    if 'REVIEW' in audit_status.values():print('WARNING: scoring audit needs review; results will be marked provisional. No scoring changes applied.',flush=True)
    status=out/'progress.json';atomic_json(status,dict(state='running',completed=[],audit=audit_status));completed=[]; findings={}
    def mark(name):
        completed.append(name);atomic_json(status,dict(state='running',completed=completed,audit=audit_status))
    try:
        for s in plan:
            folder=out/s['name'];common=['--task',s['task'],'--dataset',ds[s['task']],'--upstream',a.upstream,'--instances',s['n'],'--instance-seed',a.instance_seed,'--exclude-indices',*s['exclude']]
            invoke(['run_api.py',*common,'--model',a.model,'--base-url',a.base_url,'--key-env',a.key_env,'--thinking','disabled','--temperature',1.,'--max-tokens',512,'--timeout',180,'--budget',s['budget'],'--warmup',1,'--seeds',*s['seeds'],'--methods',*s['methods'],'--stop-mode','fixed','--stop-patience',30,'--stop-threshold',.1,'--stop-min-per-arm',10,'--stop-beta',.1,'--out',folder,'--resume'])
            rs=json.loads((folder/'results.json').read_text(encoding='utf-8'));expected=s['n']*len(s['seeds'])*len(s['methods']);keys={(r['instance_index'],r['seed'],r['method']) for r in rs}
            selected=json.loads((out/'audit'/f'{s["name"]}.json').read_text(encoding='utf-8'))['indices']
            expected_keys={(i,seed,m) for i in selected for seed in s['seeds'] for m in s['methods']}
            if len(rs)!=expected or keys!=expected_keys or any(r['n_generated']!=s['budget'] for r in rs):raise RuntimeError(f'Incomplete fixed runs: {s["name"]}')
            if s['target']:invoke(['analyze_api.py',folder/'results.json','--target',s['target']])
            findings[s['name']]=dict(n_runs=len(rs),draws=sum(r['n_generated'] for r in rs),outside_gold=sum(r['n_valid_outside_gold'] for r in rs),runs_with_outside_gold=sum(r['n_valid_outside_gold']>0 for r in rs),summary=str(folder/'summary.json'))
            mark(s['name'])
            if s['name']=='01_boolean':
                cal=out/'02_calibration';invoke(['serial_metrics.py','calibration',folder,'--out',cal]);invoke(['calibrate.py','--seeds',PROFILES[a.profile]['sim_seeds'],'--start-seed',2000,'--budget',120,'--out',cal/'synthetic']);mark('02_calibration')
            if s['name']=='03_stopping':invoke(['serial_metrics.py','stop',folder,'--out',folder]);mark('03_stopping_ablation')
        review=any(v!='PASS_CHECKS_ONLY' for v in audit_status.values()) or any(v['outside_gold'] for v in findings.values()) or manifest['upstream_revision']=='unknown'
        atomic_json(out/'validation_report.json',dict(status='PROVISIONAL_SCORING_REVIEW_REQUIRED' if review else 'COMPLETE_CHECKS_ONLY',audit=audit_status,findings=findings,completed=completed,planned_calls=total,limitations=['No claim of superiority is made automatically; inspect paired confidence intervals.','Stopping is counterfactual replay, not actual saved calls.','Real calibration uses empirical future draws with overlapping checkpoints; not exact true missing mass.','Causal/3D use existing domain-specific legacy arms; only scheduler generalization is tested.','Seeds control case ordering/scheduler; provider sampling is not seeded.','Adapter uses explicit 3D height check; official runner parity is not proven.','Gold membership used only in offline audits and evaluation.']))
        atomic_json(status,dict(state='complete',completed=completed,audit=audit_status));print(f'Completed. Review {out / "validation_report.json"}')
    except BaseException:
        atomic_json(status,dict(state='interrupted',completed=completed,audit=audit_status));raise
if __name__=='__main__':main()
