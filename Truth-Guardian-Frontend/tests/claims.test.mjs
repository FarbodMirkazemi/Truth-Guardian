import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {claimStatus,flagged,segments} from "../data/claims.mjs";
const result=JSON.parse(readFileSync(new URL("../data/peacock.json",import.meta.url),"utf8"));
test("saved result preserves exact answer and links selections to actual evidence",()=>{
 const pieces=segments(result.original_answer,result.claims);
 assert.equal(pieces.map(p=>p.text).join(""),result.original_answer);
 const supported=pieces.find(p=>p.claims.some(c=>c.claim_id==="13458_enh_c0"));
 assert.equal(supported.claims[0].verdict,"supported");
 assert.ok(supported.claims[0].evidence[0].text.includes("Peacocks"));
});
test("filter limits selection without dropping answer text",()=>{
 const pieces=segments(result.original_answer,result.claims.filter(flagged));
 assert.equal(pieces.map(p=>p.text).join(""),result.original_answer);
 assert.ok(pieces.flatMap(p=>p.claims).every(flagged));
 assert.ok(!pieces.flatMap(p=>p.claims).some(c=>c.claim_id==="13458_enh_c0"));
});
test("unicode offsets, overlapping spans and evidence states",()=>{
 const a={source_spans:[{start:1,end:3}]},b={source_spans:[{start:2,end:4}]};
 const pieces=segments("🐦abc",[a,b]);
 assert.equal(pieces.find(p=>p.text==="b").claims.length,2);
 assert.equal(claimStatus({operational_state:"insufficient_evidence"})[0],"Insufficient evidence");
 assert.equal(claimStatus({operational_state:"processing_error"})[0],"Model error");
 assert.equal(claimStatus({conflicting_evidence:true})[0],"Conflicting evidence");
});

test("saved benchmark review shows input from the same sample", () => {
 const input = JSON.parse(readFileSync(new URL("../data/peacock-input.json", import.meta.url), "utf8"));
 assert.equal(input.sample_id, result.sample_id);
 assert.match(input.question, /peacock/i);
 assert.match(input.reference_context, /native to the Indian subcontinent/);
});
