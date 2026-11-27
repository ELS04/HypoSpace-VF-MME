"""Offline tests of serial validation analyses and cost plan."""
import unittest, tempfile, json
from pathlib import Path
from serial_metrics import calibration,stop_ablation,ESTIMATORS
from validate_serial import stages,calls
from audit_scoring import inspect_instance

class SerialTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(sum(map(calls,stages('standard'))),13344)
        self.assertEqual(sum(map(calls,stages('pilot'))),1128)
        self.assertTrue(all(s['exclude']==[55,66] for s in stages('standard') if s['task']=='boolean'))
    def test_calibration_frozen_seen(self):
        rows=[]
        for i in range(12):
            arm='a' if i%2==0 else 'b';key='x' if i<4 else ('y' if arm=='a' else 'z')
            rows.append(dict(arm=arm,canonical_key=key,valid=True,prompt_sha256=arm))
        tr=dict(config=dict(method='structure_uniform',seed=43,beta=.5,warmup=1,tau=8.,instance_index=0),rows=rows)
        out=calibration(tr);self.assertEqual(len(out),len(ESTIMATORS));self.assertTrue(all(0<=r['brier']<=1 and r['n_probe_labels']>0 for r in out))
        rows[3]['prompt_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'nonstationary'):calibration(tr)
    def test_stop_ablation(self):
        rows=[]
        for t in range(1,7):
            g=dict(discovered_at_least_one=True,no_recent_discovery=t>=2,min_total_per_arm=t>=3,min_post_discovery_per_arm=True,recent_output_health=True,low_missing_mass_proxy=t>=5)
            rows.append(dict(stop_diagnostic=dict(gates=g,eligible=all(g.values())),usage=dict(total_tokens=10)))
        rr=dict(instance_index=0,seed=43,budget=6,curve=[.2,.2,.2,.4,.4,.4],first_stop_candidate=5)
        out=stop_ablation(dict(config=dict(stop_config={}),rows=rows),rr);by={r['rule']:r for r in out}
        self.assertEqual(by['patience_only']['stop_step'],2);self.assertEqual(by['gates_without_mass']['stop_step'],3);self.assertEqual(by['vfmme_stop']['saved_tokens'],10);self.assertEqual(by['vfmme_stop']['recovery_loss'],0)
    def test_scoring_audit(self):
        class Bench:
            def get_expression_mechanistic_key(self,raw):return ('VAR','x')
            def _in_space(self,raw):return True
            def validate_expression(self,raw,obs):return True,None
        class A:
            task='boolean';bench=Bench();instances=[dict(ground_truth_expressions=[dict(formula='x',mechanistic_key="('VAR','x')")])]
            def observations(self,i):return []
            def gold_keys(self,i):return [('VAR','x')]
            def safe_expression(self,raw):return True
        a=A();r=inspect_instance(a,0);self.assertFalse(r['errors']);self.assertFalse(r['mismatches'])
        a.instances[0]['ground_truth_expressions'][0]['mechanistic_key']="('VAR','y')";self.assertTrue(inspect_instance(a,0)['warnings'])
if __name__=='__main__':unittest.main(verbosity=2)
