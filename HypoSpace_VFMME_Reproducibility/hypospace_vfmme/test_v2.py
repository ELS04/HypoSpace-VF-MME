"""Offline regression tests; no provider calls, no upstream required."""
import json, os, tempfile, threading, unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from official import Adapter
from api_client import ChatClient
from run_api import run_case
from test_project import FakeAdapter

X=('VAR','x'); Y=('VAR','y'); NY=('NOT',Y)
SIMPLE=('AND',(NY,X)); MIXED=('AND',(('OR',(X,Y)),NY)); WIDE=('OR',(('NOT',X),X,Y))

class StructuredFixture(FakeAdapter):
    def structural_arm_prompts(self):
        return {'base':'','root_AND':'Root AND','mix_AND_OR':'Root AND with OR child'}
    structure_matches=staticmethod(Adapter.structure_matches)
    def parse(self,raw,obs):
        if raw=='simple': return raw,SIMPLE,SIMPLE
        if raw=='mixed': return raw,MIXED,MIXED
        if raw=='invalid': return raw,WIDE,None
        return None,None,None

class FixtureClient:
    def __init__(self,fail_after=None): self.calls=0;self.fail_after=fail_after
    def generate(self,prompt):
        if self.fail_after is not None and self.calls>=self.fail_after:raise RuntimeError('interrupted')
        assert 'SECRET_GOLD' not in prompt
        raw,finish=[('simple','stop'),('mixed','length'),('simple','stop'),('invalid','stop'),('mixed','stop'),('mixed','length'),('mixed','stop'),('invalid','stop')][self.calls%8]
        self.calls+=1
        return raw,{'total_tokens':10,'finish_reason':finish}

class TestsV2(unittest.TestCase):
    def test_templates_and_keys(self):
        a=Adapter.__new__(Adapter);a.task='boolean'
        a.bench=type('Bench',(),{'max_depth':2,'operators':{'AND','OR','NOT','NOR'},'variables':['x','y']})()
        arms=a.structural_arm_prompts()
        self.assertEqual(len(arms),10)
        self.assertTrue(a.structure_matches('root_AND',SIMPLE))
        self.assertFalse(a.structure_matches('mix_AND_OR',SIMPLE))
        self.assertTrue(a.structure_matches('mix_AND_OR',MIXED))
        self.assertTrue(a.structure_matches('wide_OR',WIDE))
        self.assertFalse(a.structure_matches('wide_OR',('OR',(X,NY))))
        self.assertTrue(a.structure_matches('neg_AND',('NOT',SIMPLE)))
        self.assertTrue(a.structure_matches('root_NOR',('NOR',(X,Y))))
        self.assertFalse(a.structure_matches('root_NOT',('NOR',(X,Y))))
        self.assertIsNone(a.structure_matches('base',MIXED))
        self.assertIsNone(a.structure_matches('root_AND',None))
        a.bench.max_depth=1
        self.assertEqual(set(a.structural_arm_prompts()),{'base','root_AND','root_OR','root_NOT'})
        a.bench.max_depth=0
        self.assertEqual(a.structural_arm_prompts(),{'base':''})
    def test_structured_budget_and_resume(self):
        a=StructuredFixture(); inst={'observation':'public','gold':[SIMPLE,MIXED,'SECRET_GOLD']}
        config={'beta':.5,'warmup':1,'tau':8.,'instance_index':0}
        for method in ('structure_uniform','structure_good_ucb','structure_vfmme'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as d:
                path=Path(d)/'trace.json';client=FixtureClient(3)
                with self.assertRaisesRegex(RuntimeError,'interrupted'):run_case(a,inst,method,8,42,client,path,config)
                client=FixtureClient();client.calls=3
                r=run_case(a,inst,method,8,42,client,path,config,True)
                self.assertEqual(client.calls,8);self.assertEqual(r['n_truncated'],2)
                self.assertEqual(r['n_recovered'],2);self.assertEqual(r['validity'],.5)
                self.assertEqual(r['total_tokens'],80);self.assertEqual(sum(r['allocation'].values()),8)
                self.assertEqual(r['n_structure_targeted'],8-r['allocation'].get('base',0))
                rows=json.loads(path.read_text())['rows']
                self.assertTrue(all(not x['valid'] and x['canonical_key'] is None for x in rows if x['truncated']))
                self.assertTrue(any(x['valid'] and x['structure_match'] is False for x in rows) or method!='structure_uniform')
                r2=run_case(a,inst,method,8,42,FixtureClient(0),path,config,True);self.assertEqual(r,r2)
    def test_thinking_payload(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                response={'choices':[{'message':{'content':'Expression: x','reasoning_content':'test'},'finish_reason':'stop'}],'usage':{'prompt_tokens':1,'completion_tokens':2,'total_tokens':3}}
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(response).encode())
            def log_message(self,*a):pass
        server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        os.environ['VFMME_TEST_KEY']='fixture-only'
        try:
            for mode in ('disabled','enabled','auto'):
                c=ChatClient(f'http://127.0.0.1:{server.server_port}','test-model','VFMME_TEST_KEY',thinking=mode)
                raw,usage=c.generate('test');self.assertEqual(raw,'Expression: x');self.assertEqual(usage['reasoning_chars'],4)
                self.assertEqual(received[-1].get('thinking'),None if mode=='auto' else {'type':mode})
        finally:server.shutdown();server.server_close();thread.join();os.environ.pop('VFMME_TEST_KEY',None)
if __name__=='__main__':unittest.main(verbosity=2)
