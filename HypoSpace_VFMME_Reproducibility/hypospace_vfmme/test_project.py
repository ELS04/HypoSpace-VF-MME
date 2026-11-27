import json, os, tempfile, threading, unittest
from pathlib import Path
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from scheduler import Controller,METHODS
from official import Adapter,freeze
from api_client import ChatClient
from run_api import run_case

class FakeAdapter:
    """Test fixture only. Never used for online or simulation result claims."""
    def __init__(self): self.generated=0;self.evaluations=0
    def observations(self,inst): return inst['observation']
    def arm_prompts(self):return {'base':'','x':'prefer x','y':'prefer y'}
    def prompt(self,obs,history,arm_prompt=''):return json.dumps({'obs':obs,'prior':history,'arm':arm_prompt})
    def parse(self,raw,obs):
        if raw=='parse-error':return None,None,None
        if raw=='bad':return raw,raw,None
        return raw,raw,raw
    def history_add(self,h,obj,key,seen):
        if obj is not None:h.append(obj)
    def gold_keys(self,inst):self.evaluations+=1;return inst['gold']
class FakeClient:
    def __init__(self,fail_after=None):self.calls=0;self.fail_after=fail_after
    def generate(self,prompt):
        assert 'SECRET_GOLD' not in prompt
        if self.fail_after is not None and self.calls>=self.fail_after:raise RuntimeError('interruption')
        raw=['x','x','y','bad','parse-error','z'][self.calls%6];self.calls+=1
        return raw,{'total_tokens':10}

class Tests(unittest.TestCase):
    def test_global_singletons(self):
        c=Controller(['a','b'],'vfmme')
        self.assertTrue(c.update('a','x'));self.assertFalse(c.update('b','x'));self.assertFalse(c.update('b',None));self.assertTrue(c.update('a','y'))
        self.assertEqual(c.estimates('a')['local_gt'],1.)
        self.assertEqual(c.estimates('a')['good_ucb'],.5)
        self.assertEqual(c.estimates('b')['good_ucb'],0.)
        self.assertEqual(c.t,4);self.assertEqual(len(c.global_counts),2)
    def test_bounds_and_budget(self):
        for method in METHODS:
            c=Controller(list(range(4)),method,seed=42)
            for i in range(100):
                a=c.choose();c.update(a,None if i%5==0 else i%7)
                for v in c.estimates(a).values():self.assertTrue(0<=v<=1)
            self.assertEqual(sum(c.n.values()),100);self.assertEqual(sum(c.rewards.values()),len(c.global_counts))
    def test_zero_valid(self):
        c=Controller(['a'],'vfmme');c.update('a',None);self.assertEqual(c.estimates('a')['vfmme'],0.)
    def test_boolean_lexical_guard(self):
        a=Adapter.__new__(Adapter)
        a.bench=type('Bench',(),{'variables':['x','y'],'operators':{'AND','OR','NOT','NOR'}})()
        self.assertTrue(a.safe_expression('x AND NOT y'));self.assertTrue(a.safe_expression('NOR(x,y)'))
        for s in ['__import__(x)','x.__class__','x(y)','x + y','True','1','x; y']:
            self.assertFalse(a.safe_expression(s),s)
    def test_freeze(self):self.assertEqual(freeze(['A',['B','C']]),('A',('B','C')))
    def test_run_case_resume(self):
        a=FakeAdapter(); inst={'observation':'public','gold':['x','y','SECRET_GOLD']};config={'beta':.5,'warmup':1,'tau':8.,'instance_index':0}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'trace.json'
            c=FakeClient(fail_after=3)
            with self.assertRaises(RuntimeError):run_case(a,inst,'vfmme',6,42,c,path,config)
            self.assertEqual(a.evaluations,0);self.assertEqual(len(json.loads(path.read_text())['rows']),3)
            client=FakeClient();client.calls=3
            r=run_case(a,inst,'vfmme',6,42,client,path,config,True)
            self.assertEqual(client.calls,6);self.assertEqual(a.evaluations,1);self.assertEqual(r['n_recovered'],2);self.assertAlmostEqual(r['recovery'],2/3);self.assertAlmostEqual(r['validity'],4/6);self.assertAlmostEqual(r['uniqueness'],4/6);self.assertEqual(r['total_tokens'],60);self.assertEqual(r['n_valid_outside_gold'],1)
            self.assertEqual(r['curve'][-1],r['recovery']);self.assertEqual(sum(r['allocation'].values()),6)
            # Completed run must resume without additional requests.
            other=FakeClient(fail_after=0);r2=run_case(a,inst,'vfmme',6,42,other,path,config,True);self.assertEqual(r,r2)
    def test_http_contract(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path,json.loads(self.rfile.read(int(self.headers['Content-Length']))),self.headers['Authorization']))
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(json.dumps({'choices':[{'message':{'content':'x'},'finish_reason':'stop'}],'usage':{'prompt_tokens':3,'completion_tokens':1,'total_tokens':4}}).encode())
            def log_message(self,*a):pass
        server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        os.environ['VFMME_TEST_KEY']='fixture-only'
        try:
            c=ChatClient(f'http://127.0.0.1:{server.server_port}/v1','test-model','VFMME_TEST_KEY');raw,usage=c.generate('test prompt');self.assertEqual(raw,'x');self.assertEqual(usage['total_tokens'],4);self.assertEqual(received[0][0],'/v1/chat/completions');self.assertEqual(received[0][1]['messages'][0]['content'],'test prompt')
        finally:server.shutdown();server.server_close();thread.join();os.environ.pop('VFMME_TEST_KEY',None)
if __name__=='__main__':unittest.main(verbosity=2)
