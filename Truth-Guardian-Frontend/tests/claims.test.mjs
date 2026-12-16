import test from "node:test";
import assert from "node:assert/strict";
import {claimStatus,segments} from "../data/claims.mjs";

test("unicode offsets, overlapping spans and evidence states",()=>{
 const a={source_spans:[{start:1,end:3}]},b={source_spans:[{start:2,end:4}]};
 const pieces=segments("🐦abc",[a,b]);
 assert.equal(pieces.find(p=>p.text==="b").claims.length,2);
 assert.equal(claimStatus({operational_state:"insufficient_evidence"})[0],"Insufficient evidence");
 assert.equal(claimStatus({operational_state:"processing_error"})[0],"Model error");
 assert.equal(claimStatus({conflicting_evidence:true})[0],"Conflicting evidence");
});
