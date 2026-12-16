import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { api, analysisRequest, ApiError } from '../lib/api.mjs';
import { backendURL, proxy } from '../lib/proxy.mjs';
import { adaptAnalysis, liveSegments, validSpan } from '../lib/adapter.mjs';
import { verdict } from '../data/verdict.mjs';
const sample=JSON.parse(fs.readFileSync(new URL('../../wp4_1/reports/sample_response_cpu.json',import.meta.url)));
const snapshot={values:{question:'Describe the Neral museum.',answer:sample.original_response},references:[{id:'0',name:'Museum.txt',text:sample.original_response}]};
const json=(data,status=200)=>Response.json(data,{status});
const req=(data={},headers={})=>new Request('http://127.0.0.1:3000/api/guardian/analyze',{method:'POST',headers:{'Content-Type':'application/json',...headers},body:JSON.stringify(data)});
test('exact text, question and ordered named reference mapping',()=>{
 const values={question:' Q ',answer:' A\n'}; const refs=[{id:7,name:'a.txt',text:' e\n'},{id:4,name:'b',text:' z '}];
 assert.deepEqual(analysisRequest(values,refs),{question:' Q ',response:' A\n',reference_context:[{doc_id:'7',text:' e\n'},{doc_id:'4',text:' z '}]});
 assert.equal(refs[0].name,'a.txt');
});
test('empty references remain an abstention request',()=>assert.deepEqual(analysisRequest(snapshot.values,[]).reference_context,[]));
test('blank input, duplicate IDs and reference count rejected',()=>{
 assert.throws(()=>analysisRequest({question:' ',answer:'A'},[]));
 assert.throws(()=>analysisRequest(snapshot.values,[{id:1,text:'a'},{id:1,text:'b'}]));
 assert.throws(()=>analysisRequest(snapshot.values,Array.from({length:21},(_,id)=>({id,text:'a'}))));
});
test('aggregate codepoint limit includes join separators',()=>{
 assert.doesNotThrow(()=>analysisRequest({question:'Q',answer:'a'},[{id:1,text:'a'.repeat(19998)}]));
 assert.throws(()=>analysisRequest({question:'Q',answer:'a'},[{id:1,text:'a'.repeat(19999)}]));
 assert.doesNotThrow(()=>analysisRequest({question:'Q',answer:'😀'.repeat(9999)},[]));
});
test('adapter preserves actual outputs without recalibration or invented corrections',()=>{
 const a=adaptAnalysis(snapshot,sample);
 assert.equal(a.result.risk_score,sample.score);assert.equal(a.backend,sample);assert.equal(a.question,snapshot.values.question);
 assert.equal(a.correction,undefined);assert.equal(a.activity,undefined);assert.equal(a.sources[0].name,'Museum.txt');
 assert.equal(a.result.claims.filter(c=>c.kind==='localization').length,2);
 const claim=a.result.claims.find(c=>c.kind==='claim');assert.equal(claim.claim_id,sample.claims[0].claim_id);assert.deepEqual(claim.evidence[0].evidence_ids,sample.claims[0].evidence[0].document_evidence_ids);
});
test('backend label authoritative; negative is not verified truth',()=>{
 assert.equal(verdict(adaptAnalysis(snapshot,sample).result)[0],'No hallucination detected');
 assert.equal(verdict({verdict:'hallucination_detected',claims:[]})[0],'Hallucination detected');
 assert.equal(verdict({verdict:'insufficient_evidence',claims:[]})[0],'Insufficient evidence');
});
test('missing optional arrays and genuine abstention supported',()=>{
 const a=adaptAnalysis(snapshot,{...sample,status:'abstained',label:'insufficient_evidence',score:null,spans:undefined,claims:undefined,warnings:undefined});
 assert.equal(a.result.risk_score,null);assert.deepEqual(a.result.claims,[]);
});
test('mismatched result or unknown contract rejected',()=>{
 assert.throws(()=>adaptAnalysis(snapshot,{...sample,original_response:'different'}));assert.throws(()=>adaptAnalysis(snapshot,{...sample,schema_version:'fake'}));
});
test('invalid spans omitted visibly; never guessed from Python offsets',()=>{
 const a=adaptAnalysis(snapshot,{...sample,spans:[{start:1,end:3,text:'bad'}],claims:[{...sample.claims[0],source_spans:[{start:0,end:30,text:sample.original_response}]}]});
 assert.equal(a.result.claims.length,1);assert.deepEqual(a.result.claims[0].source_spans,[]);assert.equal(a.warnings.length,3);
});
test('UTF16 English Persian RTL emoji combining multiline with overlaps and adjacency',()=>{
 const text='A😀 سلام e\u0301\nZ'; const a={source_spans:[{start:1,end:3},{start:3,end:8}]};const b={source_spans:[{start:3,end:10}]};
 const pieces=liveSegments(text,[a,b]);assert.equal(pieces.map(p=>p.text).join(''),text);assert.equal(pieces[1].text,'😀');assert.equal(pieces.find(p=>p.start===3).claims.length,2);
 assert.equal(validSpan(text,2,3),false);assert.equal(validSpan(text,-1,3),false);assert.equal(validSpan(text,0,999),false);assert.equal(validSpan(text,1,3,'😀'),true);
});
test('API client sends actual body and signal and requests no cache',async()=>{
 let options;const result=await api('analyze',{body:{x:1},fetcher:async(url,o)=>{options=o;assert.equal(url,'/api/guardian/analyze');return json(sample)}});
 assert.equal(result.score,sample.score);assert.equal(options.body,'{"x":1}');assert.equal(options.cache,'no-store');assert.ok(options.signal);
});
for(const [code,status] of [['queue_saturated',429],['request_timeout',504],['model_not_ready',503],['invalid_request',422],['device_out_of_memory',503]]) test('structured API failure '+code,async()=>{
 await assert.rejects(api('analyze',{body:{},fetcher:async()=>json({error:{code,message:'safe',retryable:true}},status)}),e=>e instanceof ApiError&&e.code===code&&e.status===status);
});
test('backend restart/network failure is explicit and retryable',async()=>{await assert.rejects(api('health',{fetcher:async()=>{throw new Error('private/path')}}),e=>e.code==='backend_unavailable'&&!e.message.includes('private'));assert.deepEqual(await api('health',{fetcher:async()=>json({status:'ok'})}),{status:'ok'});});
test('client cancellation never promises native work stopped',async()=>{const controller=new AbortController();controller.abort();await assert.rejects(api('analyze',{signal:controller.signal,fetcher:async()=>{throw new Error()}}),e=>e.code==='cancelled'&&e.message.includes('may still'));});
test('client deadline explicit',async()=>{await assert.rejects(api('analyze',{timeout:1,fetcher:async(_,o)=>new Promise((_,reject)=>o.signal.addEventListener('abort',()=>reject(new Error()))) }),e=>e.code==='request_timeout');});
test('only fixed loopback backend origins accepted',()=>{assert.equal(backendURL('http://localhost:8766'),'http://localhost:8766');for(const s of ['https://example.com','http://127.0.0.1:8766/path','http://user:pass@127.0.0.1','http://127.0.0.1?url=evil'])assert.throws(()=>backendURL(s));});
test('proxy transparently forwards exact JSON to genuine API path',async()=>{const body=analysisRequest(snapshot.values,snapshot.references);const out=await proxy(req(body),'analyze',{fetcher:async(url,o)=>{assert.equal(url,'http://127.0.0.1:8766/api/v1/analyze');assert.deepEqual(JSON.parse(o.body),body);assert.equal(o.redirect,'error');return json(sample)}});assert.equal(out.status,200);assert.equal((await out.json()).score,sample.score);assert.equal(out.headers.get('cache-control'),'no-store');});
test('proxy rejects external origins, unknown operations, oversized bodies, invalid targets',async()=>{
 assert.equal((await proxy(req({}, {origin:'https://evil.example'}),'analyze')).status,403);
 assert.equal((await proxy(req(),'unknown')).status,404);
 assert.equal((await proxy(req('x'.repeat(524289)),'analyze')).status,413);
 assert.equal((await proxy(req(),'analyze',{target:'http://evil.example'})).status,503);
 assert.equal((await proxy(new Request('http://127.0.0.1:3000/api/guardian/analyze'),'analyze')).status,405);
});
test('proxy network errors sanitized and backpressure passed through',async()=>{
 const r=await proxy(req(),'analyze',{fetcher:async()=>{throw new Error('C:/private/secret')}});assert.equal(r.status,503);assert.doesNotMatch(await r.text(),/secret|private/);
 const q=await proxy(req(),'analyze',{fetcher:async()=>json({error:{code:'queue_saturated'}},429)});assert.equal(q.status,429);
});
test('Next normalized URL still checks exact validated browser Host origin',async()=>{
 const r=new Request('http://localhost:3000/api/guardian/analyze',{method:'POST',headers:{host:'127.0.0.1:3000',origin:'http://127.0.0.1:3000','content-type':'application/json'},body:'{}'});
 assert.equal((await proxy(r,'analyze',{fetcher:async()=>json(sample)})).status,200);
 const evil=new Request('http://localhost:3000/api/guardian/health',{headers:{host:'evil.example',origin:'https://evil.example'}});
 assert.equal((await proxy(evil,'health')).status,403);
});
test('proxy total deadline bounds a slowly streaming body',async()=>{
 let interval;let cancelled=false;const body=new ReadableStream({start(c){interval=setInterval(()=>c.enqueue(new Uint8Array([32])),5)},cancel(){cancelled=true;clearInterval(interval)}});
 const request=new Request('http://127.0.0.1:3000/api/guardian/analyze',{method:'POST',headers:{'content-type':'application/json'},body,duplex:'half'});
 const start=Date.now();const r=await proxy(request,'analyze',{timeout:30,fetcher:async()=>{throw new Error('must not forward incomplete body')}});assert.equal(r.status,504);assert.ok(Date.now()-start<1000);assert.ok(cancelled);
});
test('JSON lookalike content type is rejected',async()=>assert.equal((await proxy(req({}, {'content-type':'application/jsonp'}),'analyze')).status,415));
test('oversize rejection does not wait on stalled stream cancellation',async()=>{
 const body=new ReadableStream({start(c){c.enqueue(new Uint8Array(524289))},cancel(){return new Promise(()=>{})}});
 const request=new Request('http://127.0.0.1:3000/api/guardian/analyze',{method:'POST',headers:{'content-type':'application/json'},body,duplex:'half'});
 const response=await proxy(request,'analyze');assert.equal(response.status,413);
});
