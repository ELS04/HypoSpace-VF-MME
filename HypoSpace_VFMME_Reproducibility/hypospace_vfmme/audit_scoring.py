"""Preflight evaluator consistency. Never passes gold information to generation."""
import argparse, ast, json, math, random
from pathlib import Path
from official import Adapter, freeze
from run_api import atomic_json, hash_file, git_revision

def inspect_instance(a, idx):
    inst=a.instances[idx]; obs=a.observations(inst); keys=a.gold_keys(inst)
    entries=inst[{'boolean':'ground_truth_expressions','causal':'ground_truth_graphs','3d':'ground_truth_structures'}[a.task]]
    errors=[]; warnings=[]; mismatches=[]
    if not keys: errors.append('empty gold keys')
    if len(keys)!=len(set(keys)): errors.append('duplicate gold keys: denominator ambiguous')
    if len(keys)!=len(entries): errors.append('gold key count differs from serialized entries')
    for i,g in enumerate(entries):
        try:
            if a.task=='boolean':
                raw=g['formula']; stored=g.get('mechanistic_key')
                expected=freeze(ast.literal_eval(stored) if isinstance(stored,str) else stored)
                if not a.safe_expression(raw): raise ValueError('gold formula fails lexical guard')
                key=freeze(a.bench.get_expression_mechanistic_key(raw))
                in_space=a.bench._in_space(raw)
                valid=a.bench.validate_expression(raw,obs)[0] if in_space else False
            elif a.task=='causal':
                obj=a.module.CausalGraph.from_dict(g); expected=obj.get_hash();key=expected
                in_space=True;valid=a.bench.validate_hypothesis(obj,obs)
            else:
                layers=g['layers']
                if layers and isinstance(layers[0],str):
                    n=math.isqrt(len(layers[0]));layers=[[[int(x) for x in layer[j*n:(j+1)*n]] for j in range(n)] for layer in layers]
                obj=a.module.Structure3D(layers);expected=obj.get_hash();obj=obj.normalize();key=obj.get_hash()
                in_space=len(obj.layers)<=int(a.bench.metadata.get('max_height',3));valid=in_space and a.bench.validate_structure_matches_observations(obj,obs)
            if key!=expected or not valid or key not in set(keys):
                mismatches.append(dict(entry=i,key_matches=key==expected,in_space=bool(in_space),valid=bool(valid),in_gold=key in set(keys)))
        except Exception as e:
            mismatches.append(dict(entry=i,error=f'{type(e).__name__}: {e}'))
    if mismatches: warnings.append('gold round-trip discrepancies; inspect before official-equivalence claim')
    return dict(index=idx,n_entries=len(entries),n_keys=len(keys),errors=errors,warnings=warnings,mismatches=mismatches)

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=['boolean','causal','3d']);p.add_argument('--dataset',required=True);p.add_argument('--upstream',default='upstream');p.add_argument('--instances',type=int,required=True);p.add_argument('--instance-seed',type=int,required=True);p.add_argument('--exclude-indices',nargs='*',type=int,default=[]);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ad=Adapter(a.task,a.upstream,a.dataset);pool=[i for i in range(len(ad.instances)) if i not in a.exclude_indices];indices=random.Random(a.instance_seed).sample(pool,a.instances)
    cases=[inspect_instance(ad,i) for i in indices]
    prior=None
    if a.task=='boolean' and len(ad.instances)>66:
        inst=ad.instances[66]
        if inst.get('observation_set_id')=='n4_inputs_00_01_10_11_outputs_0010':
            obj,_,key=ad.parse('Expression: (x OR y) AND (x AND NOT y)',ad.observations(inst));prior=dict(index=66,parsed=obj is not None,online_valid=key is not None,in_gold=key in set(ad.gold_keys(inst)) if key is not None else False)
    status='FAIL' if any(c['errors'] for c in cases) else 'REVIEW' if any(c['warnings'] for c in cases) or (prior and prior['online_valid'] and not prior['in_gold']) else 'PASS_CHECKS_ONLY'
    result=dict(task=a.task,status=status,revision=git_revision(a.upstream),dataset_sha256=hash_file(a.dataset),indices=indices,cases=cases,prior_discrepancy_probe=prior,limits='Checks serialized gold and one prior discrepancy, not proof of enumeration completeness or official runner parity.')
    a.out.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.out,result);print(f'{a.task} scoring audit: {status}; {a.out}',flush=True)
    if status=='FAIL':raise SystemExit(2)
if __name__=='__main__':main()
