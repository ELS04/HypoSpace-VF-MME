import json,zipfile,hashlib,collections,functools,ast,statistics as st
from pathlib import Path
import argparse
from official import Adapter,freeze
p=argparse.ArgumentParser(); p.add_argument("--upstream",default="upstream"); p.add_argument("--dataset",default="data/boolean.json"); p.add_argument("--archive",required=True); p.add_argument("--out",default="boolean_offline_replay.json"); args=p.parse_args()
ad=Adapter('boolean',args.upstream,args.dataset); b=ad.bench
from boolean_dataset import BooleanExpression,BooleanDiscoveryGame
z=zipfile.ZipFile(args.archive); names={n.replace(chr(92),'/'):n for n in z.namelist()}; audit_name=next(n for n in names if n.endswith('audit/01_boolean.json')); prefix=audit_name[:-len('audit/01_boolean.json')]; audit=json.loads(z.read(names[audit_name]))
assert hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()==audit['dataset_sha256'], 'Dataset SHA-256 mismatch'
print('hash match True')
exprs=BooleanDiscoveryGame.generate_all_expressions(b.variables,b.operators,b.max_depth,b.mechanistic_opts); ek={e.mechanistic_key(**b.mechanistic_opts):e for e in exprs}; print('enum',len(ek),b.metadata['hypothesis_space_size'])
allgold=set().union(*(set(ad.gold_keys(i)) for i in ad.instances));print('key set matches',len(allgold),len(ek),len(allgold-ek.keys()),len(ek.keys()-allgold))
print('instance gold mismatch',sum(set(ad.gold_keys(i))!={k for k,e in ek.items() if all(e.evaluate(o.inputs)==o.output for o in ad.observations(i))} for i in ad.instances))
@functools.lru_cache(None)
def check_gold(formula):
 e=BooleanExpression(formula,b.variables,b.operators);return b._in_space(formula),b._get_ast_depth(e.sympy_expr),e.mechanistic_key(**b.mechanistic_opts)
for stage in ['01_boolean','03_stopping']:
 a=json.loads(z.read(names[prefix+f'audit/{stage}.json'])); stats=collections.Counter()
 for idx in a['indices']:
  for g in ad.instances[idx]['ground_truth_expressions']:
   valid,d,key=check_gold(g['formula']); expected=freeze(ast.literal_eval(g['mechanistic_key'])); stats['total']+=1;stats['key mismatch']+=key!=expected;stats['space failure']+=not valid;stats['depth failure']+=d>b.max_depth
 print(stage,stats)
@functools.lru_cache(None)
def evaluate(idx,expr):
 key=b.get_expression_mechanistic_key(expr); ins=b._in_space(expr); val=b.validate_expression(expr,ad.observations(ad.instances[idx]))[0];return freeze(key),ins,val
allruns=[]; diag=collections.Counter(); outkeys=collections.Counter(); examples={}
for name, archive_name in names.items():
 rel=name.removeprefix(prefix)
 if not (rel.startswith(('01_boolean/traces/','03_stopping/traces/')) and rel.endswith('.json')):continue
 t=json.loads(z.read(archive_name)); cfg=t['config']; idx=cfg['instance_index']; method=cfg['method']; gt=ad.gold_keys(ad.instances[idx]); gs=set(gt); keys=set(); vals=set(); compatible=set(); orig=set(); nvalid=0; ncomp=0; c=[]; cc=[]; old=[]; unsafe=0
 for row in t['rows']:
  diag['draws']+=1
  expr=b.parse_llm_response(row['raw']); trunc=row['usage'].get('finish_reason')=='length'; key=None; ins=False; val=False
  if expr and ad.safe_expression(expr):
   key,ins,val=evaluate(idx,expr)
  elif expr:
   unsafe+=1;diag['lexical_guard']+=1
  if trunc: diag['truncated']+=1
  if ins and key: keys.add(key)
  if val:
   nvalid+=1
   if key: vals.add(key)
  if not trunc and key in gs:
   compatible.add(key); ncomp+=1
  if row['canonical_key']:
   orig.add(ast.literal_eval(row['canonical_key']))
   if ast.literal_eval(row['canonical_key']) not in gs:
    outkeys[row['canonical_key']]+=1; examples[row['canonical_key']]=expr
  c.append(sum(g in vals for g in gt)/len(gt));cc.append(sum(g in compatible for g in gt)/len(gt));old.append(sum(g in orig for g in gt)/len(gt))
  diag['orig_valid_mismatch']+=bool(row['valid'])!=(not trunc and ins and val and key is not None)
  diag['key_mismatch']+=bool(row['valid']) and row['canonical_key']!=repr(key)
  if val and not ins:diag['valid_without_space']+=1
  if trunc and key in gs and val:diag['truncated_gold_valid']+=1
 allruns.append(dict(stage=rel.split('/')[0],instance=idx,seed=cfg['seed'],method=method,n=len(t['rows']),old_rr=old[-1],official_rr=c[-1],enumerated_rr=cc[-1],official_vr=nvalid/len(c),official_nr=len(keys)/len(c),enum_vr=ncomp/len(c),old_curve=old,official_curve=c,enum_curve=cc,unsafe=unsafe))
print('diagnostics',diag,'unique out keys',len(outkeys));print('outside',outkeys.most_common(12));print(examples)
for k in sorted(set((r['stage'],r['method']) for r in allruns)):
 rows=[r for r in allruns if (r['stage'],r['method'])==k]; print(k,len(rows),{v:round(st.mean(r[v] for r in rows),6) for v in ['old_rr','official_rr','enumerated_rr','official_vr','official_nr','enum_vr']})
Path(args.out).write_text(json.dumps(allruns,indent=2))

# Paired bootstrap by instance, averaging repeated seeds before resampling.
import numpy as np
main=[r for r in allruns if r['stage']=='01_boolean']
d={(r['instance'],r['seed'],r['method']):r for r in main}
ids=sorted({r['instance'] for r in main}); seeds=sorted({r['seed'] for r in main})
rng=np.random.default_rng(827); ix=rng.integers(0,len(ids),size=(20000,len(ids)))
for metric in ('old_rr','official_rr','enumerated_rr'):
 for method in ('plain','memory','structure_uniform','structure_good_ucb'):
  v=np.array([st.mean(d[i,j,'structure_vfmme'][metric]-d[i,j,method][metric] for j in seeds) for i in ids])
  print(metric,method,'delta_pp',v.mean()*100,'CI95_pp',np.quantile(v[ix].mean(axis=1),[.025,.975])*100)
