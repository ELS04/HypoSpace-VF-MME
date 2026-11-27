"""Offline analyses of fixed-budget traces; no API calls."""
import argparse,csv,json,math,statistics
from pathlib import Path
from scheduler import Controller
from run_api import atomic_json

ESTIMATORS=('local_gt','good_ucb','vfmme','vfmme_no_pool','vfmme_no_global')

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def trace_for(folder,r,task='boolean'):
    return load(Path(folder)/'traces'/f'{task}_{r["instance_index"]}_{r["seed"]}_{r["method"]}.json')
def write_csv(path,rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def calibration(trace):
    """Uniform fixed-prompt histories: freeze seen set; evaluate on next per-arm draws.
    Brier is per Bernoulli observation; MAE is versus noisy empirical fraction.
    Overlapping checkpoints are not independent. Report case-level averages.
    """
    rows=trace['rows'];cfg=trace['config'];arms=list(dict.fromkeys(r['arm'] for r in rows));K=len(arms)
    if cfg['method'] not in ('structure_uniform','uniform'):raise ValueError('Calibration requires uniform trace')
    if any(len({r['prompt_sha256'] for r in rows if r['arm']==k})!=1 for k in arms):raise ValueError('Prompt is nonstationary')
    c=Controller(arms,'uniform',cfg['seed'],cfg['beta'],cfg['warmup'],cfg['tau']); errors={m:[] for m in ESTIMATORS}; brier={m:[] for m in ESTIMATORS};n_probe=0
    for t,row in enumerate(rows):
        c.update(row['arm'],row['canonical_key'] if row['valid'] else None)
        if (t+1)%K or t+1<2*K or len(rows)-(t+1)<K:continue
        seen=set(c.global_counts)
        for k in arms:
            future=[r for r in rows[t+1:] if r['arm']==k][:2]
            if not future:continue
            labels=[int(r['valid'] and r['canonical_key'] not in seen) for r in future]
            n_probe+=len(labels)
            est=c.estimates(k)
            for m in ESTIMATORS:
                errors[m].append(abs(est[m]-statistics.mean(labels)))
                brier[m].extend((est[m]-y)**2 for y in labels)
    if not n_probe:raise ValueError('Not enough calibration draws; use budget >= 3 * arm count')
    return [dict(instance_index=cfg['instance_index'],seed=cfg['seed'],estimator=m,mae_empirical=statistics.mean(errors[m]),brier=statistics.mean(brier[m]),n_probe_labels=n_probe) for m in ESTIMATORS]

def stop_ablation(trace,result):
    rows=trace['rows'];cfg=trace['config']['stop_config'];budget=len(rows);curve=result['curve']
    if budget!=result['budget'] or len(curve)!=budget:raise ValueError('Stopping ablation requires full fixed-budget traces')
    candidates={'fixed':budget,'patience_only':None,'gates_without_mass':None,'vfmme_stop':None}
    for t,r in enumerate(rows,1):
        d=r['stop_diagnostic'];g=d['gates']
        if candidates['patience_only'] is None and g['discovered_at_least_one'] and g['no_recent_discovery']:candidates['patience_only']=t
        if candidates['gates_without_mass'] is None and all(v for k,v in g.items() if k not in ('low_missing_mass_proxy','zero_hit_confirmation')):candidates['gates_without_mass']=t
        if candidates['vfmme_stop'] is None and d['eligible']:candidates['vfmme_stop']=t
    if candidates['vfmme_stop']!=result['first_stop_candidate']:raise ValueError('Shadow stop mismatch')
    tokens=[r['usage'].get('total_tokens') for r in rows];total=sum(tokens) if all(isinstance(v,int) for v in tokens) else None
    out=[]
    for m,t in candidates.items():
        step=t if t is not None else budget;used=sum(tokens[:step]) if total is not None else None
        out.append(dict(instance_index=result['instance_index'],seed=result['seed'],rule=m,triggered=m!='fixed' and t is not None,stop_step=step,recovery=curve[step-1],recovery_loss=curve[-1]-curve[step-1],saved_calls=budget-step,used_tokens=used,saved_tokens=total-used if total is not None else None))
    return out

def analyze_calibration(folder,out):
    trials=[]
    for r in load(Path(folder)/'results.json'):
        if r['method']=='structure_uniform':trials.extend(calibration(trace_for(folder,r)))
    write_csv(out/'real_calibration_trials.csv',trials)
    summary=[]
    for m in ESTIMATORS:
        rs=[r for r in trials if r['estimator']==m];summary.append(dict(estimator=m,n_cases=len(rs),mean_brier=statistics.mean(r['brier'] for r in rs),mean_mae_empirical=statistics.mean(r['mae_empirical'] for r in rs)))
    write_csv(out/'real_calibration_summary.csv',summary)

def analyze_stop(folder,out):
    trials=[]
    for r in load(Path(folder)/'results.json'):trials.extend(stop_ablation(trace_for(folder,r),r))
    write_csv(out/'stop_ablation_trials.csv',trials);summary=[]
    for m in ('fixed','patience_only','gates_without_mass','vfmme_stop'):
        rs=[r for r in trials if r['rule']==m];summary.append(dict(rule=m,n_cases=len(rs),triggered=sum(r['triggered'] for r in rs),mean_recovery=statistics.mean(r['recovery'] for r in rs),mean_recovery_loss=statistics.mean(r['recovery_loss'] for r in rs),total_saved_calls=sum(r['saved_calls'] for r in rs),total_saved_tokens=sum(r['saved_tokens'] for r in rs) if all(r['saved_tokens'] is not None for r in rs) else None))
    write_csv(out/'stop_ablation_summary.csv',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibration','stop']);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);(analyze_calibration if a.mode=='calibration' else analyze_stop)(a.folder,a.out)
