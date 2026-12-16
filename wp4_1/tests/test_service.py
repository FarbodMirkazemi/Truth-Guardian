import asyncio
import json
import pathlib
import sys
import threading
import time
import tempfile
import os
import subprocess
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'wp4_1/src'))
from fastapi.testclient import TestClient
from pydantic import ValidationError
from truth_guardian_service.app import create_app
from truth_guardian_service.settings import Settings
from truth_guardian_service.schemas import AnalysisRequest, AnalysisResult, Components, Span, localized_spans, utf16_offset, THRESHOLD
from truth_guardian_service.service import InferenceService, ServiceError
from truth_guardian_service.model import ModelFailure, FrozenModel

class FakeModel:
    def __init__(self, settings):
        self.device = 'cpu'
        self.init_count = self.calls = 0
        self.closed = False
        self.loads = {'mock': 1}
        self.gate = None
        self.entered = threading.Event()
        self.raise_next = False

    def initialize(self):
        self.init_count += 1

    def analyze(self, request, analysis_id):
        self.entered.set()
        if self.gate:
            self.gate.wait(2)
        self.calls += 1
        if self.raise_next:
            self.raise_next = False
            raise RuntimeError('private C:/Users/example/file secret text')
        if not request.context().strip():
            return AnalysisResult(analysis_id=analysis_id, status='abstained', label='insufficient_evidence', decision=None, original_response=request.response, device='cpu', policy_sha256='0'*64, duration_seconds=0., abstention_reasons=['missing_evidence'])
        return AnalysisResult(analysis_id=analysis_id, status='completed', label='hallucination_detected', decision=1, score=.6, original_response=request.response, component_scores=Components(lettuce_large=.7, clean_hybrid=.5), duration_seconds=.01, device='cpu', policy_sha256='0'*64)

    def close(self):
        self.closed = True

def wait_ready(client):
    for _ in range(100):
        if client.get('/api/v1/ready').status_code == 200:
            return
        time.sleep(.01)
    raise AssertionError('Mock worker did not initialize')

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(), FakeModel)
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        self.client.__enter__()
        wait_ready(self.client)

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_ready_metadata(self):
        self.assertEqual(self.client.get('/api/v1/health').status_code, 200)
        self.assertTrue(self.client.get('/api/v1/ready').json()['ready'])
        data = self.client.get('/api/v1/model').json()
        self.assertEqual(data['threshold'], THRESHOLD)
        self.assertFalse(data['additional_fusion_calibration'])

    def test_analysis_and_persistent_worker(self):
        model = self.app.state.service.model
        for _ in range(2):
            r = self.client.post('/api/v1/analyze', json={'question':'q', 'response':'a', 'reference_context':'e'})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()['score'], .6)
            self.assertIsNone(r.json()['calibrated_probability'])
        self.assertIs(model, self.app.state.service.model)
        self.assertEqual(model.init_count, 1)

    def test_missing_evidence(self):
        for evidence in [None, '', '  ', [], [{'doc_id':'a', 'text':'  '}]]:
            r = self.client.post('/api/v1/analyze', json={'question':'q', 'response':'a', 'reference_context':evidence})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()['status'], 'abstained')
            self.assertIsNone(r.json()['decision'])

    def test_invalid_requests(self):
        for payload in [{}, {'question':'q','response':'  '}, {'question':3,'response':'a'}, {'question':'','response':'a'}, {'question':'q','response':'a','label':1}, {'question':'q','response':'a','reference_context':{}}, {'question':'q','response':'a','reference_context':[{'doc_id':'x','text':'a'},{'doc_id':'x','text':'b'}]}]:
            r = self.client.post('/api/v1/analyze', json=payload)
            self.assertEqual(r.status_code, 422, r.text)
            self.assertEqual(r.json()['error']['code'], 'invalid_request')

    def test_malformed_json(self):
        r = self.client.post('/api/v1/analyze', content=b'{', headers={'content-type':'application/json'})
        self.assertEqual(r.status_code, 422)
        self.assertNotIn('input', r.json()['error'])

    def test_invalid_encoding_and_method_errors_are_structured(self):
        r=self.client.post('/api/v1/analyze',content=b'\xff',headers={'content-type':'application/json'})
        self.assertEqual(r.status_code,400)
        self.assertEqual(r.json()['error']['code'],'invalid_request')
        r=self.client.get('/api/v1/analyze')
        self.assertEqual(r.status_code,405)
        self.assertEqual(r.json()['error']['code'],'method_not_allowed')

    def test_input_size(self):
        r = self.client.post('/api/v1/analyze', json={'question':'q','response':'a','reference_context':'x'*100000})
        self.assertEqual(r.status_code, 413)

    def test_body_limit(self):
        r = self.client.post('/api/v1/analyze', content=b'x'*524289)
        self.assertEqual(r.status_code, 413)

    def test_recovery_and_sanitized_errors(self):
        self.app.state.service.model.raise_next = True
        r = self.client.post('/api/v1/analyze', json={'question':'q','response':'a','reference_context':'e'})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn('private', r.text)
        self.assertNotIn('C:/', r.text)
        r = self.client.post('/api/v1/analyze', json={'question':'q','response':'a','reference_context':'e'})
        self.assertEqual(r.status_code, 200)

    def test_no_default_cors(self):
        r = self.client.get('/api/v1/health', headers={'Origin':'https://example.com'})
        self.assertNotIn('access-control-allow-origin', r.headers)

    def test_untrusted_host(self):
        self.assertEqual(self.client.get('/api/v1/health', headers={'Host':'evil.example'}).status_code, 400)

    def test_openapi(self):
        spec = self.client.get('/openapi.json').json()
        self.assertIn('/api/v1/analyze', spec['paths'])
        self.assertFalse(spec['components']['schemas']['AnalysisRequest']['additionalProperties'])

    def test_explicit_cors(self):
        app = create_app(Settings(cors_origins=['http://localhost:3000']), FakeModel)
        with TestClient(app, base_url="http://127.0.0.1") as c:
            r = c.options('/api/v1/analyze', headers={'Origin':'http://localhost:3000','Access-Control-Request-Method':'POST'})
            self.assertEqual(r.headers.get('access-control-allow-origin'),'http://localhost:3000')

    def test_chunked_body_limit(self):
        def pieces():
            yield b'x'*300000
            yield b'y'*300000
        r = self.client.post('/api/v1/analyze', content=pieces())
        self.assertEqual(r.status_code,413)

    def test_api_timeout_is_structured(self):
        app=create_app(Settings(timeout_seconds=.05),FakeModel)
        with TestClient(app,base_url='http://127.0.0.1') as c:
            wait_ready(c)
            app.state.service.model.gate=threading.Event()
            r=c.post('/api/v1/analyze',json={'question':'q','response':'a','reference_context':'e'})
            self.assertEqual(r.status_code,504)
            self.assertEqual(r.json()['error']['code'],'request_timeout')
            self.assertTrue(app.state.service.busy)
            app.state.service.model.gate.set()

    def test_readiness_failure_is_observable(self):
        class Bad(FakeModel):
            def initialize(self):
                raise ModelFailure('artifact_integrity')
        app=create_app(Settings(),Bad)
        with TestClient(app,base_url='http://127.0.0.1') as c:
            for _ in range(100):
                r=c.get('/api/v1/ready')
                if r.json()['state']=='failed':
                    break
                time.sleep(.01)
            self.assertEqual(r.status_code,503)
            self.assertEqual(r.json()['error_code'],'artifact_integrity')
            r=c.post('/api/v1/analyze',json={'question':'q','response':'a'})
            self.assertEqual(r.status_code,503)

class SchemaTests(unittest.TestCase):
    def test_cli_help_advertises_separate_port_without_model_boot(self):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'wp4_1/src'))
        p=subprocess.run([sys.executable,'-m','truth_guardian_service','--help'],env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn('default: 8766',p.stdout)
        self.assertIn('Annotation Studio keeps 8765',p.stdout)

    def test_unicode_spans(self):
        for text in ['English\ntext', 'فارسی', 'فارسی English 🧪', 'a😀b', 'e\u0301x']:
            for a in range(len(text)):
                z = localized_spans(text, [{'start':a,'end':a+1,'text':text[a:a+1],'score':.7}])[0]
                encoded = text.encode('utf-16-le')
                self.assertEqual(encoded[z.start_utf16*2:z.end_utf16*2].decode('utf-16-le'), text[a:a+1])

    def test_invalid_offsets(self):
        with self.assertRaises(ValueError):
            localized_spans('abc', [{'start':0,'end':2,'text':'wrong','score':.9}])
        with self.assertRaises(ValueError):
            utf16_offset('a', 2)

    def test_surrogate_rejected(self):
        with self.assertRaises(ValidationError):
            AnalysisRequest(question='q', response='\ud800')

    def test_settings(self):
        for kwargs in [{'device':'gpu'}, {'queue_capacity':0}, {'cors_origins':['*']}, {'cors_origins':['https://public.example']}]:
            with self.assertRaises(ValidationError):
                Settings(**kwargs)

    def test_fusion_threshold_integrity(self):
        base=dict(analysis_id='x', status='completed', label='hallucination_detected', decision=1, score=THRESHOLD, component_scores=Components(lettuce_large=THRESHOLD,clean_hybrid=THRESHOLD), original_response='a', duration_seconds=0., device='cpu', policy_sha256='0'*64)
        self.assertEqual(AnalysisResult(**base).decision, 1)
        for changes in [{'threshold':.5}, {'decision':0}, {'score':.9}]:
            with self.assertRaises(ValidationError):
                AnalysisResult(**(base|changes))

    def test_policy_integrity_failure(self):
        model = FrozenModel(Settings())
        try:
            with patch('truth_guardian_service.model.file_hash', return_value='wrong'):
                with self.assertRaises(ModelFailure):
                    model.initialize()
        finally:
            model.close()

    def test_unavailable_cuda_is_not_silently_substituted(self):
        model=FrozenModel(Settings(device='cuda'))
        try:
            with patch('torch.cuda.is_available',return_value=False):
                with self.assertRaises(ModelFailure) as cm:
                    model.initialize()
            self.assertEqual(cm.exception.code,'device_unavailable')
        finally:
            model.close()

    def test_duplicate_process_lock(self):
        from filelock import FileLock
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder)
            path=root/'wp4_1/runtime/inference.lock'
            path.parent.mkdir(parents=True)
            with FileLock(path):
                model=FrozenModel(Settings(root=root))
                with self.assertRaises(ModelFailure) as cm:
                    model.initialize()
                self.assertEqual(cm.exception.code,'model_already_in_use')
                model.close()

class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def ready(self, settings=None, factory=FakeModel):
        self.service = InferenceService(settings or Settings(queue_capacity=1), factory)
        self.service.start()
        for _ in range(100):
            if self.service.state != 'starting':
                return self.service
            await asyncio.sleep(.01)
        self.fail('worker initialization stuck')

    async def asyncTearDown(self):
        if hasattr(self, 'service'):
            if getattr(self.service.model, 'gate', None):
                self.service.model.gate.set()
            await self.service.close()

    def request(self):
        return AnalysisRequest(question='q', response='a', reference_context='e')

    async def test_saturation(self):
        s = await self.ready()
        s.model.gate = threading.Event()
        first = asyncio.create_task(s.submit(self.request(), '1'))
        while not s.busy:
            await asyncio.sleep(.005)
        second = asyncio.create_task(s.submit(self.request(), '2'))
        await asyncio.sleep(.02)
        with self.assertRaises(ServiceError) as cm:
            await s.submit(self.request(), '3')
        self.assertEqual(cm.exception.code, 'queue_saturated')
        s.model.gate.set()
        await asyncio.gather(first, second)
        self.assertEqual(s.model.calls, 2)

    async def test_queued_cancellation(self):
        s = await self.ready()
        s.model.gate = threading.Event()
        first = asyncio.create_task(s.submit(self.request(), '1'))
        while not s.busy:
            await asyncio.sleep(.005)
        second = asyncio.create_task(s.submit(self.request(), '2'))
        await asyncio.sleep(.01)
        second.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await second
        s.model.gate.set()
        await first
        await asyncio.sleep(.1)
        self.assertEqual(s.model.calls, 1)

    async def test_timeout_keeps_worker_reserved(self):
        s = await self.ready(Settings(timeout_seconds=.05))
        s.model.gate = threading.Event()
        with self.assertRaises(ServiceError) as cm:
            await s.submit(self.request(), '1')
        self.assertEqual(cm.exception.code, 'request_timeout')
        self.assertTrue(s.busy)
        s.model.gate.set()
        await asyncio.sleep(.1)
        await s.submit(self.request(), '2')

    async def test_initialization_failure(self):
        class Bad(FakeModel):
            def initialize(self):
                raise ModelFailure('artifact_integrity')
        s = await self.ready(factory=Bad)
        self.assertEqual(s.state, 'failed')
        with self.assertRaises(ServiceError):
            await s.submit(self.request(), '1')

    async def test_shutdown(self):
        s = await self.ready()
        self.assertTrue(await s.close())
        self.assertTrue(s.model.closed)
        with self.assertRaises(ServiceError):
            await s.submit(self.request(), '1')

    async def test_duplicate_start_rejected(self):
        s = await self.ready()
        with self.assertRaises(RuntimeError):
            s.start()

    async def test_initializing_not_ready(self):
        self.service = InferenceService(Settings(), FakeModel)
        with self.assertRaises(ServiceError):
            await self.service.submit(self.request(),'x')

    async def test_fatal_device_fallback_disables_worker(self):
        class Bad(FakeModel):
            def analyze(self,*args):
                raise ModelFailure('unexpected_device_fallback')
        s = await self.ready(factory=Bad)
        with self.assertRaises(ServiceError):
            await s.submit(self.request(),'x')
        self.assertEqual(s.state,'failed')
        with self.assertRaises(ServiceError):
            await s.submit(self.request(),'y')

    async def test_mock_oom_is_explicit_and_next_request_recovers(self):
        import torch
        class OOMOnce(FakeModel):
            def analyze(self,*args):
                if not getattr(self,'raised',False):
                    self.raised=True
                    raise torch.cuda.OutOfMemoryError('synthetic OOM')
                return super().analyze(*args)
        s=await self.ready(factory=OOMOnce)
        with self.assertRaises(ServiceError) as cm:
            await s.submit(self.request(),'x')
        self.assertEqual(cm.exception.code,'device_out_of_memory')
        self.assertEqual(cm.exception.http_status,503)
        self.assertIsNotNone(await s.submit(self.request(),'y'))

if __name__ == '__main__':
    unittest.main()
