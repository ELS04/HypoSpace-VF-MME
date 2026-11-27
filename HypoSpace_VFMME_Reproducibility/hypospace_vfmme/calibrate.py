"""Paired estimation benchmark on identical histories, not policy-selected states."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scheduler import Controller
from simulate import make_world, SCENARIOS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=80);p.add_argument('--start-seed',type=int,default=1000);p.add_argument('--budget',type=int,default=120);p.add_argument('--out',default='results/calibration');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    methods=('local_gt','good_ucb','vfmme','vfmme_no_pool','vfmme_no_global'); rows=[]
    for scenario in SCENARIOS:
        for seed in range(a.start_seed,a.start_seed+a.seeds):
            keys,probs,_=make_world(scenario,seed)
            streams=[np.random.default_rng(np.random.SeedSequence([seed,1234,k])).choice(len(p),a.budget,p=p) for k,p in enumerate(probs)]
            c=Controller(range(6),'uniform',seed); errors={m:[] for m in methods}; sq={m:[] for m in methods}
            for t in range(a.budget):
                if t>=18:
                    for k in c.arms:
                        truth=sum(p for j,p in zip(keys[k],probs[k]) if j is not None and j not in c.global_counts)
                        est=c.estimates(k)
                        for m in methods: errors[m].append(abs(est[m]-truth));sq[m].append((est[m]-truth)**2)
                k=c.choose();c.update(k,keys[k][streams[k][c.n[k]]])
            for m in methods: rows.append(dict(scenario=scenario,seed=seed,method=m,mae=float(np.mean(errors[m])),mse=float(np.mean(sq[m]))))
        print(scenario,{m:round(float(np.mean([r['mae'] for r in rows if r['scenario']==scenario and r['method']==m])),4) for m in methods},flush=True)
    (out/'trials.json').write_text(json.dumps(rows)); summary=[];rng=np.random.default_rng(987)
    for scenario in (*SCENARIOS,'ALL'):
        sub=[r for r in rows if scenario=='ALL' or r['scenario']==scenario]; ours={(r['scenario'],r['seed']):r for r in sub if r['method']=='vfmme'}
        for m in methods:
            rs=[r for r in sub if r['method']==m]; delta=np.array([r['mae']-ours[r['scenario'],r['seed']]['mae'] for r in rs]);boots=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
            summary.append(dict(scenario=scenario,method=m,n=len(rs),mae=float(np.mean([r['mae'] for r in rs])),rmse=float(np.sqrt(np.mean([r['mse'] for r in rs]))),method_minus_ours=float(delta.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975))))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
if __name__=='__main__':main()
