"""Optional plots from completed results. No API calls. Requires matplotlib."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def label(m):return {'plain':'Plain','memory':'Memory','uniform':'Uniform','structure_uniform':'Struct. Uniform','good_ucb':'Good-UCB','structure_good_ucb':'Struct. Good-UCB','vfmme':'VF-MME','structure_vfmme':'Struct. VF-MME','local_gt':'Local GT','vfmme_no_pool':'No pooling','vfmme_no_global':'No global singleton'}.get(m,m)
def color(m):
    return '#176B87' if m in ('vfmme','structure_vfmme','vfmme_stop') else {'plain':'#6B7280','memory':'#C47C28','uniform':'#8E8C6D','structure_uniform':'#8E8C6D','good_ucb':'#7B63A4','structure_good_ucb':'#7B63A4','local_gt':'#9CA3AF','vfmme_no_pool':'#A7B6C2','vfmme_no_global':'#8295A4'}.get(m,'#87929E')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--replay',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);r=a.results
    def save(fig,name):fig.tight_layout();fig.savefig(a.out/(name+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)
    for task in ('01_boolean','04_causal','05_voxel'):
        data=load(r/task/'results.json'); methods=list(dict.fromkeys(x['method'] for x in load(r/task/'summary.json')));fig,ax=plt.subplots(figsize=(7,4.4))
        for m in methods:
            rows=[x for x in data if x['method']==m];ids=sorted({x['instance_index'] for x in rows}); curves=np.array([np.mean([x['curve'] for x in rows if x['instance_index']==i],axis=0) for i in ids]);y=curves.mean(axis=0); ax.plot(np.arange(1,len(y)+1),y*100,label=label(m),lw=2.5 if 'vfmme' in m else 1.5,color=color(m))
        ax.set(xlabel='Candidate draws',ylabel='Mean recovery (%)',title=task.split('_',1)[1].title()+' — fixed budget');ax.set_ylim(bottom=0,top=105 if task=='04_causal' else None);ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,task+'_recovery_curve')
        comp=read(r/task/'paired_comparison.csv');fig,ax=plt.subplots(figsize=(7,3.5));y=np.arange(len(comp));v=np.array([float(x['delta_rr'])*100 for x in comp]);lo=np.array([float(x['ci_low'])*100 for x in comp]);hi=np.array([float(x['ci_high'])*100 for x in comp]);ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',capsize=4);ax.axvline(0,ls='--',color='gray');ax.set_yticks(y,[label(x['baseline']) for x in comp]);ax.set(xlabel='VF-MME minus baseline (percentage points)',title=task.split('_',1)[1].title()+' — paired 95% bootstrap intervals');save(fig,task+'_paired_ci')
    syn=[x for x in read(r/'02_calibration/synthetic/summary.csv') if x['scenario']=='ALL'];fig,ax=plt.subplots(figsize=(7,4));ax.bar([label(x['method']) for x in syn],[float(x['mae']) for x in syn],color=[color(x['method']) for x in syn]);ax.set(ylabel='MAE (lower is better)',title='Synthetic missing-mass estimation');ax.tick_params(axis='x',rotation=20);save(fig,'synthetic_mae')
    real=read(r/'02_calibration/real_calibration_summary.csv');fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(real));ax.bar(x-.18,[float(v['mean_brier']) for v in real],width=.36,label='Brier');ax.bar(x+.18,[float(v['mean_mae_empirical']) for v in real],width=.36,label='Empirical MAE');ax.set_xticks(x,[label(v['estimator']) for v in real],rotation=20,ha='right');ax.set(title='Real uniform traces — predictive error',ylabel='Error');ax.legend();save(fig,'real_calibration')
    st=read(r/'03_stopping/stop_ablation_summary.csv');cap=sum(x['budget'] for x in load(r/'03_stopping/results.json'));fig,ax=plt.subplots(figsize=(7,4));
    for row in st:
        x=100*(1-int(row['total_saved_calls'])/cap);y=100*float(row['mean_recovery']);ax.scatter(x,y,s=60,color=color(row['rule']));ax.annotate(row['rule'].replace('_',' '),(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set(xlim=(20,108),xlabel='Candidate budget used (%)',ylabel='Mean recovery (%)',title='Counterfactual stopping replay (not live savings)');ax.grid(alpha=.2);save(fig,'stop_tradeoff')
    if a.replay:
        data=[x for x in load(a.replay) if x['stage']=='01_boolean']; methods=list(dict.fromkeys(x['method'] for x in load(r/'01_boolean/summary.json')));fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(methods));
        for i,(metric,l) in enumerate([('old_rr','Original'),('official_rr','Official function replay'),('enumerated_rr','Enumeration diagnostic')]):ax.bar(x+(i-1)*.24,[100*np.mean([z[metric] for z in data if z['method']==m]) for m in methods],width=.24,label=l)
        ax.set_xticks(x,[label(m) for m in methods],rotation=15,ha='right');ax.set(ylabel='Mean recovery (%)',title='Same Boolean outputs, three scoring policies');ax.legend(fontsize=8);save(fig,'scoring_robustness')
    print('Saved figures to',a.out)
if __name__=='__main__':main()
