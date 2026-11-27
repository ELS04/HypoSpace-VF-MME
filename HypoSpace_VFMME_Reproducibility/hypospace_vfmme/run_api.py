"""Official HypoSpace online benchmark, one domain per process."""
import argparse, hashlib, json, random, time, csv, subprocess
from pathlib import Path
from collections import Counter
from scheduler import Controller,METHODS
from official import Adapter
from api_client import ChatClient
from stopping import StopConfig, StopTracker, TARGETS

STRUCTURE_METHODS={'structure_uniform':'uniform','structure_good_ucb':'good_ucb','structure_vfmme':'vfmme'}
ONLINE_METHODS=('plain','memory',*METHODS,*STRUCTURE_METHODS)
VERSION='v2.1-stop'

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def git_revision(root):
    try:return subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):return 'unknown'


def run_case(adapter,instance,method,budget,seed,client,trace_path,config,resume=False):
    obs=adapter.observations(instance)
    structured=method in STRUCTURE_METHODS
    arms=adapter.structural_arm_prompts() if structured else (adapter.arm_prompts() if method not in ('plain','memory') else {'base':''})
    policy=STRUCTURE_METHODS.get(method,method if method not in ('plain','memory') else 'uniform')
    controller=Controller(arms,policy,seed,config['beta'],config['warmup'],config['tau'])
    history=[]; seen_all=set(); rows=[]; valid_count=0
    stop_mode=config.get('stop_mode','fixed')
    tracker=StopTracker(arms,budget,StopConfig(**config.get('stop_config',{}))) if method in TARGETS else None
    if trace_path.exists():
        if not resume: raise FileExistsError(f'{trace_path} exists; use --resume or new --out')
        state=json.loads(trace_path.read_text(encoding='utf-8'))
        if state['config']!=config: raise RuntimeError('Resume config differs; use new output directory')
        rows=state['rows']
        if len(rows)>budget:raise RuntimeError('Trace longer than budget')
    def ingest(arm,raw,usage):
        nonlocal valid_count
        truncated=usage.get('finish_reason')=='length'
        obj,all_key,valid_key=(None,None,None) if truncated else adapter.parse(raw,obs)
        # Keep only distinct valid prior hypotheses in the memory baseline.
        if method=='memory' and valid_key is not None and valid_key not in controller.global_counts:
            adapter.history_add(history,obj,all_key,seen_all)
        if all_key is not None:seen_all.add(all_key)
        valid_count+=int(valid_key is not None)
        novel=controller.update(arm,valid_key)
        match=adapter.structure_matches(arm,all_key) if structured else None
        return obj is not None,all_key,valid_key,novel,match
    # Deterministic reconstruction also consumes every RNG choice.
    for i,row in enumerate(rows):
        arm=controller.choose()
        if arm!=row['arm']:raise RuntimeError('Trace/scheduler mismatch; cannot safely resume')
        parsed,all_key,valid_key,novel,match=ingest(arm,row['raw'],row['usage'])
        if novel != row['new_valid']:raise RuntimeError('Trace novelty mismatch; cannot safely resume')
        if tracker:
            diagnostic=tracker.observe(controller,rows[:i+1])
            if row.get('stop_diagnostic') != diagnostic:raise RuntimeError('Trace stopping diagnostic mismatch; cannot safely resume')
            if stop_mode=='adaptive' and diagnostic['eligible'] and i+1<len(rows):raise RuntimeError('Trace continued past adaptive stop')
    for t in range(len(rows),budget):
        if stop_mode=='adaptive' and tracker and tracker.first_candidate is not None:break
        arm=controller.choose(); est=controller.estimates(arm); prompt=adapter.prompt(obs,history if method=='memory' else [],arms[arm])
        raw,usage=client.generate(prompt)
        parsed,all_key,valid_key,novel,match=ingest(arm,raw,usage)
        rows.append({'step':t+1,'arm':arm,'raw':raw,'truncated':usage.get('finish_reason')=='length','structure_match':match,'parsed':parsed,'in_space':all_key is not None,'valid':valid_key is not None,'new_valid':novel,'canonical_key':repr(valid_key) if valid_key is not None else None,'all_key':repr(all_key) if all_key is not None else None,'estimates_before':est,'n_unique_valid':len(controller.global_counts),'usage':usage,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
        if tracker:rows[-1]['stop_diagnostic']=tracker.observe(controller,rows)
        atomic_json(trace_path,{'config':config,'rows':rows})
    n_generated=len(rows)
    stop_reason='low_estimated_yield' if n_generated<budget else 'budget_exhausted'
    atomic_json(trace_path,{'config':config,'rows':rows,'stop_reason':stop_reason,'n_generated':n_generated})
    # The scheduler has now finished. The denominator and membership check
    # are read only for evaluation; never used in prompt or allocation.
    gt=adapter.gold_keys(instance)
    if not gt:raise ValueError('No ground-truth keys found in selected instance')
    hits=sum(key in controller.global_counts for key in gt)
    unique_valid=len(controller.global_counts)
    usage=[r['usage'].get('total_tokens') for r in rows]
    token_total=sum(usage) if all(isinstance(x,int) for x in usage) else None
    # Official Boolean denominator counts GT list entries; causal/3D use hashes.
    recovered=set(); curve=[]; gt_repr=Counter(map(repr,gt)); running=0
    for r in rows:
        key=r['canonical_key']
        if key is not None and key not in recovered:
            recovered.add(key);running+=gt_repr[key]
        curve.append(running/len(gt))
    targeted=[r for r in rows if structured and r['arm']!='base']
    assessable=[r for r in targeted if r.get('structure_match') is not None]
    matched=sum(r.get('structure_match') is True for r in targeted)
    truncated=sum(r['usage'].get('finish_reason')=='length' for r in rows)
    first_candidate=tracker.first_candidate if tracker else None
    shadow_step=first_candidate if stop_mode=='fixed' else None
    shadow_tokens=sum(usage[:shadow_step]) if shadow_step is not None and all(isinstance(x,int) for x in usage[:shadow_step]) else None
    shadow_rr=curve[shadow_step-1] if shadow_step is not None else None
    # AUC over the full planned horizon: after an actual stop, coverage is
    # held constant. Keep the observed curve separate from padding.
    auc_observed=sum(curve)/n_generated
    auc_horizon=(sum(curve)+(budget-n_generated)*curve[-1])/budget
    return dict(stop_mode=stop_mode,stop_reason=stop_reason,n_generated=n_generated,n_saved_vs_cap=budget-n_generated,first_stop_candidate=first_candidate,shadow_stop_step=shadow_step,shadow_recovery=shadow_rr,shadow_tokens=shadow_tokens,shadow_recovery_loss=hits/len(gt)-shadow_rr if shadow_rr is not None else None,shadow_saved_candidates=n_generated-shadow_step if shadow_step is not None else None,shadow_saved_tokens=token_total-shadow_tokens if token_total is not None and shadow_tokens is not None else None,stop_diagnostic=tracker.latest if tracker else None,auc_observed=auc_observed,n_truncated=truncated,truncation_rate=truncated/n_generated,n_structure_targeted=len(targeted),n_structure_assessable=len(assessable),n_structure_matched=matched,structure_adherence=matched/len(targeted) if targeted else None,structure_adherence_assessable=matched/len(assessable) if assessable else None,instance_index=config['instance_index'],instance_id=str(instance.get('observation_set_id',config['instance_index'])),method=method,seed=seed,budget=budget,n_ground_truths=len(gt),validity=valid_count/n_generated,uniqueness=len(seen_all)/n_generated,recovery=hits/len(gt),auc=auc_horizon,n_recovered=hits,n_unique_valid=unique_valid,n_valid_outside_gold=sum(k not in set(gt) for k in controller.global_counts),total_tokens=token_total,token_usage_missing=sum(x is None for x in usage),allocation=dict(controller.n),curve=curve)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=('boolean','causal','3d'),required=True);p.add_argument('--upstream',default='upstream');p.add_argument('--dataset',required=True);p.add_argument('--model');p.add_argument('--base-url',default='https://api.openai.com/v1');p.add_argument('--key-env',default='OPENAI_API_KEY');p.add_argument('--temperature',type=float,default=.7);p.add_argument('--thinking',choices=('auto','enabled','disabled'),default='auto');p.add_argument('--omit-temperature',action='store_true');p.add_argument('--max-tokens',type=int,default=512);p.add_argument('--token-field',choices=('max_tokens','max_completion_tokens'),default='max_tokens');p.add_argument('--timeout',type=int,default=120);p.add_argument('--budget',type=int,default=120);p.add_argument('--instances',type=int,default=5);p.add_argument('--instance-seed',type=int,default=33550336);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--methods',choices=ONLINE_METHODS,nargs='+',default=['memory','uniform','good_ucb','vfmme']);p.add_argument('--warmup',type=int,default=3);p.add_argument('--beta',type=float,default=.5);p.add_argument('--tau',type=float,default=8.);p.add_argument('--out',default='results/api');p.add_argument('--resume',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--exclude-indices',type=int,nargs='*',default=[],help='Exclude development instances before sampling')
    p.add_argument('--stop-mode',choices=('fixed','adaptive'),default='fixed')
    p.add_argument('--stop-rule',choices=('heuristic','conservative'),default='heuristic')
    p.add_argument('--stop-patience',type=int,default=30)
    p.add_argument('--stop-threshold',type=float,default=.05)
    p.add_argument('--stop-min-per-arm',type=int,default=10)
    p.add_argument('--stop-min-since-novel',type=int,default=2)
    p.add_argument('--stop-beta',type=float,default=.1)
    p.add_argument('--stop-max-unusable-rate',type=float,default=.2)
    p.add_argument('--stop-alpha',type=float,default=.05)
    a=p.parse_args()
    try:
        stop_config=StopConfig(a.stop_patience,a.stop_threshold,a.stop_min_per_arm,a.stop_min_since_novel,a.stop_beta,a.stop_max_unusable_rate,a.stop_rule,a.stop_alpha)
    except ValueError as e:p.error(str(e))
    if a.stop_mode=='adaptive' and not any(m in TARGETS for m in a.methods):p.error('Adaptive stopping requires vfmme or structure_vfmme')
    if len(set(a.seeds))!=len(a.seeds):p.error('Seeds must be distinct')
    # Fixed runs retain original scheduling and also record a counterfactual stop.
    # Adaptive stops only VF-MME methods; all baselines remain fixed-budget.
    if a.task!='boolean' and any(m in STRUCTURE_METHODS for m in a.methods):p.error('Structure methods currently support Boolean only')
    if len(set(a.methods))!=len(a.methods):p.error('Methods must be distinct')
    if min(a.budget,a.instances,a.warmup,a.max_tokens)<=0 or a.beta<0 or a.tau<0: p.error('Invalid budget, instance count or controller parameters')
    adapter=Adapter(a.task,a.upstream,a.dataset)
    pool=[i for i in range(len(adapter.instances)) if i not in set(a.exclude_indices)]
    if not pool or any(i<0 or i>=len(adapter.instances) for i in a.exclude_indices):p.error('Invalid exclusions or empty candidate pool')
    if a.instances>len(pool):p.error(f'Requested {a.instances} instances but only {len(pool)} eligible')
    indices=random.Random(a.instance_seed).sample(pool,a.instances)
    arms=adapter.arm_prompts();print('Legacy arm definitions:',json.dumps(arms,indent=2));print('Selected indices:',indices)
    struct_arms=adapter.structural_arm_prompts() if a.task=='boolean' else {}
    if struct_arms:print('V2 structural arms:',json.dumps(struct_arms,indent=2))
    rev=git_revision(a.upstream);ds=hash_file(a.dataset)
    if a.audit:
        for idx in indices:
            inst=adapter.instances[idx];gold=adapter.gold_keys(inst);assert gold,f'Empty GT: {idx}'
            # Smoke-check official prompt and key shape without LLM calls.
            assert adapter.prompt(adapter.observations(inst),[],next(iter(arms.values())))
            for prompt in struct_arms.values():assert adapter.prompt(adapter.observations(inst),[],prompt)
            print('Audit:',idx,'gold keys=',len(gold))
        print('AUDIT PASS: dataset and official API surfaces loaded. This is not an online benchmark.');return
    calls=len(indices)*len(a.seeds)*len(a.methods)*a.budget
    print('Maximum planned candidate/API requests:',calls)
    for method in a.methods:
        if method in TARGETS:
            arm_set=struct_arms if method in STRUCTURE_METHODS else arms
            st=StopTracker(arm_set,a.budget,stop_config)
            minimum=max(len(arm_set)*max(a.warmup,stop_config.min_per_arm),stop_config.patience,len(arm_set)*stop_config.min_since_novel)
            if a.stop_rule=='conservative':minimum=max(minimum,len(arm_set)*st.confirmation_draws)
            print(f'{method}: stop mode={a.stop_mode}, rule={a.stop_rule}, minimum possible stop step >= {minimum}')
            if minimum>=a.budget:print('WARNING: budget too small for an early stop under these gates.')
    if any(m not in ('plain','memory') for m in a.methods) and a.budget<=max(len(arms),len(struct_arms) if any(m in STRUCTURE_METHODS for m in a.methods) else 0)*a.warmup:print('WARNING: adaptive budget may be exhausted in warmup; use more candidates or lower --warmup.')
    if a.dry_run:return
    if not a.model:p.error('--model is required for API runs')
    client=ChatClient(a.base_url,a.model,a.key_env,None if a.omit_temperature else a.temperature,a.max_tokens,a.timeout,a.token_field,a.thinking)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'traces').mkdir(exist_ok=True)
    rows=[]
    for seed in a.seeds:
        for idx in indices:
            order=list(a.methods);random.Random(seed*100003+idx).shuffle(order)
            for method in order:
                config=dict(version=VERSION,thinking=a.thinking,task=a.task,upstream_revision=rev,dataset_sha256=ds,instance_index=idx,instance_seed=a.instance_seed,model=a.model,base_url=a.base_url,temperature=None if a.omit_temperature else a.temperature,max_tokens=a.max_tokens,token_field=a.token_field,budget=a.budget,seed=seed,method=method,beta=a.beta,tau=a.tau,warmup=a.warmup,stop_mode=a.stop_mode if method in TARGETS else 'fixed',stop_config=stop_config.as_dict())
                trace=out/'traces'/f'{a.task}_{idx}_{seed}_{method}.json'
                row=run_case(adapter,adapter.instances[idx],method,a.budget,seed,client,trace,config,a.resume)
                rows.append(row);atomic_json(out/'results.json',rows)
                print(f'{method} | instance={idx} | seed={seed} | RR={row["recovery"]:.4f} | VR={row["validity"]:.4f} | tokens={row["total_tokens"]} | draws={row["n_generated"]}/{a.budget} | stop={row["stop_reason"]} | candidate={row["first_stop_candidate"]}',flush=True)
    fields=[k for k in rows[0] if k not in ('curve','allocation','stop_diagnostic')]
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    summary=[]
    for m in a.methods:
        rs=[r for r in rows if r['method']==m];n=len(rs)
        summary.append(dict(method=m,n=n,mean_recovery=sum(r['recovery'] for r in rs)/n,mean_validity=sum(r['validity'] for r in rs)/n,mean_uniqueness=sum(r['uniqueness'] for r in rs)/n,mean_auc=sum(r['auc'] for r in rs)/n,truncation_rate=sum(r['n_truncated'] for r in rs)/sum(r['n_generated'] for r in rs),structure_adherence=sum(r['n_structure_matched'] for r in rs)/sum(r['n_structure_targeted'] for r in rs) if sum(r['n_structure_targeted'] for r in rs) else None,structure_adherence_assessable=sum(r['n_structure_matched'] for r in rs)/sum(r['n_structure_assessable'] for r in rs) if sum(r['n_structure_assessable'] for r in rs) else None,total_tokens=sum(r['total_tokens'] for r in rs) if all(r['total_tokens'] is not None for r in rs) else None))
    for item in summary:
        rs=[r for r in rows if r['method']==item['method']]
        shadows=[r for r in rs if r['shadow_stop_step'] is not None]
        item.update(mean_generated=sum(r['n_generated'] for r in rs)/len(rs),
                    total_generated=sum(r['n_generated'] for r in rs),
                    early_stops=sum(r['n_generated']<r['budget'] for r in rs),
                    shadow_triggered=len(shadows),
                    mean_shadow_recovery_loss=sum(r['shadow_recovery_loss'] for r in shadows)/len(shadows) if shadows else None,
                    shadow_saved_candidates=sum(r['shadow_saved_candidates'] for r in shadows),
                    shadow_saved_tokens=sum(r['shadow_saved_tokens'] for r in shadows) if all(r['shadow_saved_tokens'] is not None for r in shadows) else None)
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
