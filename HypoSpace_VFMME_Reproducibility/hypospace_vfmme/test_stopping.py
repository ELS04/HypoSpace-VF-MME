"""Offline stopping tests with deterministic fixture candidates, no API calls."""
import tempfile, unittest, json, math
from pathlib import Path
from run_api import run_case
from stopping import StopConfig, StopTracker
from scheduler import Controller
from test_project import FakeAdapter

class SequenceClient:
    def __init__(self, seq, fail_after=None, start=0):
        self.seq=seq; self.calls=start; self.fail_after=fail_after
    def generate(self,prompt):
        assert 'SECRET_GOLD' not in prompt
        if self.fail_after is not None and self.calls>=self.fail_after:raise RuntimeError('interrupted')
        raw=self.seq[min(self.calls,len(self.seq)-1)];self.calls+=1
        return raw,{'finish_reason':'length' if raw=='truncated' else 'stop','total_tokens':10}

class StopTests(unittest.TestCase):
    def case(self, path, mode, seq, budget=30, fail_after=None, start=0, resume=False, **kw):
        adapter=FakeAdapter()
        # Small thresholds for fixture tests only; not production tuning.
        settings=dict(patience=4,threshold=.3,min_per_arm=2,min_since_novel=1,beta=0,max_unusable_rate=.2)
        settings.update(kw)
        config=dict(beta=.5,warmup=1,tau=8.,instance_index=0,stop_mode=mode,stop_config=settings)
        client=SequenceClient(seq,fail_after,start)
        try:
            result=run_case(adapter,{'observation':'public','gold':['x','y','SECRET_GOLD']},'vfmme',budget,42,client,path,config,resume)
        except RuntimeError:
            self.assertEqual(adapter.evaluations,0)
            raise
        self.assertEqual(adapter.evaluations,1)
        return result,client.calls

    def test_fixed_shadow_vs_adaptive(self):
        with tempfile.TemporaryDirectory() as d:
            seq=['x']*18+['y']*12
            fixed,n=self.case(Path(d)/'fixed.json','fixed',seq)
            adaptive,m=self.case(Path(d)/'adaptive.json','adaptive',seq)
            self.assertEqual(n,30);self.assertLess(m,18)
            self.assertEqual(m,fixed['shadow_stop_step']);self.assertEqual(m,adaptive['n_generated'])
            self.assertEqual(adaptive['recovery'],fixed['shadow_recovery']);self.assertEqual(adaptive['total_tokens'],fixed['shadow_tokens'])
            self.assertEqual(adaptive['validity'],1.);self.assertAlmostEqual(adaptive['uniqueness'],1/m)
            self.assertEqual(adaptive['stop_reason'],'low_estimated_yield');self.assertEqual(adaptive['n_saved_vs_cap'],30-m)
            self.assertIsNone(adaptive['shadow_recovery_loss']);self.assertAlmostEqual(fixed['shadow_recovery_loss'],1/3)
            self.assertAlmostEqual(adaptive['auc'],1/3);self.assertEqual(len(adaptive['curve']),m)
            r2,calls=self.case(Path(d)/'adaptive.json','adaptive',seq,fail_after=0,resume=True)
            self.assertEqual(calls,0);self.assertEqual(r2,adaptive)
    def test_resume_before_stop(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.json'
            with self.assertRaisesRegex(RuntimeError,'interrupted'):self.case(p,'adaptive',['x'],fail_after=3)
            r,c=self.case(p,'adaptive',['x'],start=3,resume=True)
            expected,_=self.case(Path(d)/'fresh.json','adaptive',['x'])
            self.assertEqual(r,expected);self.assertEqual(c,r['n_generated'])
    def test_zero_valid_and_truncation_guard(self):
        with tempfile.TemporaryDirectory() as d:
            for i,seq in enumerate([['bad'],['x']+['truncated']*29]):
                r,n=self.case(Path(d)/f'{i}.json','adaptive',seq)
                self.assertEqual(n,30);self.assertEqual(r['stop_reason'],'budget_exhausted')
                self.assertIsNone(r['first_stop_candidate'])
            self.assertFalse(r['stop_diagnostic']['gates']['recent_output_health'])
    def test_discovery_resets_post_counts(self):
        c=Controller(['a','b'],'vfmme',warmup=1)
        tracker=StopTracker(c.arms,30,StopConfig(patience=1,min_per_arm=1,min_since_novel=1,beta=0,threshold=.9))
        rows=[]
        for arm,key in [('a','x'),('b','x'),('a','y')]:
            novel=c.update(arm,key);rows.append(dict(arm=arm,new_valid=novel,parsed=True,truncated=False))
            diag=tracker.observe(c,rows)
        self.assertEqual(diag['no_new_steps'],0)
        self.assertTrue(all(v['n_since_last_novel']==0 for v in diag['per_arm'].values()))
        self.assertFalse(diag['eligible'])
    def test_conservative_confirmation(self):
        c=Controller(['a','b'],'vfmme',warmup=1)
        conf=StopConfig(patience=1,threshold=.5,min_per_arm=1,min_since_novel=1,rule='conservative',alpha=.05)
        tr=StopTracker(c.arms,100,conf)
        m=tr.confirmation_draws
        self.assertLessEqual(2*101*(1-conf.threshold)**m,conf.alpha)
        rows=[]
        for arm,key in [('a','x')]+[(a,'x') for _ in range(m) for a in ['a','b']]:
            novel=c.update(arm,key);rows.append(dict(arm=arm,new_valid=novel,parsed=True,truncated=False));d=tr.observe(c,rows)
            if len(rows)<1+2*m:self.assertFalse(d['eligible'])
        self.assertTrue(d['eligible'])
    def test_config_validation(self):
        for kw in [dict(threshold=0),dict(patience=0),dict(beta=float('nan')),dict(min_since_novel=0),dict(alpha=1),dict(rule='unknown')]:
            with self.assertRaises(ValueError):StopConfig(**kw)

if __name__=='__main__':unittest.main(verbosity=2)
