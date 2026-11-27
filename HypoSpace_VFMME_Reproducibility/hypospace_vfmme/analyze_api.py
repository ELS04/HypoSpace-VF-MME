"""Paired, instance-clustered summary of completed online runs."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('--target',default='vfmme');p.add_argument('--out',type=Path);a=p.parse_args();rows=json.loads(a.results.read_text());methods=sorted({r['method'] for r in rows});out=a.out or a.results.parent/'paired_comparison.csv'
    target={(r['instance_index'],r['seed']):r for r in rows if r['method']==a.target}; result=[];rng=np.random.default_rng(987)
    for m in methods:
        if m==a.target:continue
        baseline={(r['instance_index'],r['seed']):r for r in rows if r['method']==m};keys=sorted(target.keys()&baseline.keys())
        if not keys:continue
        by_inst={}
        for k in keys:by_inst.setdefault(k[0],[]).append(target[k]['recovery']-baseline[k]['recovery'])
        inst_d=np.array([np.mean(v) for v in by_inst.values()]);boot=inst_d[rng.integers(0,len(inst_d),(5000,len(inst_d)))].mean(axis=1)
        result.append(dict(target=a.target,baseline=m,paired_runs=len(keys),instances=len(inst_d),target_rr=np.mean([target[k]['recovery'] for k in keys]),baseline_rr=np.mean([baseline[k]['recovery'] for k in keys]),delta_rr=inst_d.mean(),ci_low=np.quantile(boot,.025) if len(inst_d)>1 else None,ci_high=np.quantile(boot,.975) if len(inst_d)>1 else None,target_mean_tokens=np.mean([target[k]['total_tokens'] for k in keys]) if all(target[k]['total_tokens'] is not None for k in keys) else None,baseline_mean_tokens=np.mean([baseline[k]['total_tokens'] for k in keys]) if all(baseline[k]['total_tokens'] is not None for k in keys) else None))
    if not result:raise ValueError('No paired results. Need complete runs of target and at least one baseline.')
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print(json.dumps(result,indent=2,default=float))
if __name__=='__main__':main()
