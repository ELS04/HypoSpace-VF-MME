import argparse,csv,json
from pathlib import Path
import numpy as np
from scheduler import Controller,METHODS
SCENARIOS=('uniform_disjoint','skew_disjoint','heterogeneous','overlap','high_overlap','all_invalid_arm','rare_tail','balanced_overlap')
def make_world(name,seed):
    rng=np.random.default_rng(seed); probs=[]; keys=[]; offset=0
    for a in range(6):
        if name=='uniform_disjoint': size=24; valid=.85; alpha=0; shared=0
        elif name=='skew_disjoint': size=30; valid=.85; alpha=1.1+.12*a; shared=0
        elif name=='heterogeneous': size=[5,12,25,50,80,110][a]; valid=[.95,.9,.8,.65,.45,.25][a]; alpha=.4; shared=0
        elif name=='overlap': size=[12,18,25,36,50,70][a]; valid=[.95,.9,.8,.75,.65,.5][a]; alpha=.65; shared=min(size-1,10)
        elif name=='high_overlap': size=35; valid=.85; alpha=1.2; shared=28
        elif name=='all_invalid_arm': size=32; valid=[0,.1,.35,.65,.85,.95][a]; alpha=.5; shared=10
        elif name=='rare_tail': size=75; valid=.9; alpha=[2.5,2,1.5,1,.7,.2][a]; shared=15
        elif name=='balanced_overlap': size=40; valid=.8; alpha=.5; shared=20
        else: raise ValueError(name)
        ids=list(range(shared))+list(range(1000+offset,1000+offset+size-shared)); offset+=size-shared
        weights=np.arange(1,size+1,dtype=float)**(-alpha); rng.shuffle(weights); weights*=rng.lognormal(0,.15,size); weights/=weights.sum()
        keys.append(ids+[None]); probs.append(np.r_[weights*valid,1-valid])
    universe=set(k for ks,ps in zip(keys,probs) for k,p in zip(ks,ps) if k is not None and p>0)
    return keys,probs,universe

def trial(name,seed,budget,method,beta):
    keys,probs,universe=make_world(name,seed)
    streams=[np.random.default_rng(np.random.SeedSequence([seed,1234,a])).choice(len(p),budget,p=p) for a,p in enumerate(probs)]
    c=Controller(range(6),method,seed,beta); curve=[]; valid=0; errors=[]
    for t in range(budget):
        a=c.choose(); n=c.n[a]; key=keys[a][streams[a][n]]
        if n:
            truth=sum(p for k,p in zip(keys[a],probs[a]) if k is not None and k not in c.global_counts)
            est=c.estimates(a).get(method,c.estimates(a)['good_ucb']); errors.append(abs(truth-est))
        valid+=key is not None; c.update(a,key); curve.append(len(c.global_counts)/len(universe))
    return dict(scenario=name,seed=seed,method=method,budget=budget,recovery=curve[-1],auc=float(np.mean(curve)),validity=valid/budget,discovered=len(c.global_counts),mae=float(np.mean(errors)) if errors else 0,allocation=list(c.n.items()),curve=curve)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=60); p.add_argument('--start-seed',type=int,default=1000); p.add_argument('--budget',type=int,default=120); p.add_argument('--beta',type=float,default=.5); p.add_argument('--out',default='results/simulation'); args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for scenario in SCENARIOS:
        for seed in range(args.start_seed,args.start_seed+args.seeds):
            for method in METHODS: rows.append(trial(scenario,seed,args.budget,method,args.beta))
        print(scenario, {m:round(100*np.mean([r['recovery'] for r in rows if r['scenario']==scenario and r['method']==m]),2) for m in METHODS},flush=True)
    (out/'trials.json').write_text(json.dumps(rows)); summary=[]; rng=np.random.default_rng(987)
    for scenario in (*SCENARIOS,'ALL'):
        subset=[r for r in rows if scenario=='ALL' or r['scenario']==scenario]; ours={(r['scenario'],r['seed']):r for r in subset if r['method']=='vfmme'}
        for method in METHODS:
            rs=[r for r in subset if r['method']==method]; delta=np.array([ours[r['scenario'],r['seed']]['recovery']-r['recovery'] for r in rs]); boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
            summary.append(dict(scenario=scenario,method=method,n=len(rs),recovery=np.mean([r['recovery'] for r in rs]),auc=np.mean([r['auc'] for r in rs]),validity=np.mean([r['validity'] for r in rs]),mae=np.mean([r['mae'] for r in rs]),ours_minus_method=delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('Saved',out)
if __name__=='__main__': main()
