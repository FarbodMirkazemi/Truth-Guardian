export function claimStatus(c) {
 if(c.kind==="localization")return ["Suspect span (Lettuce)","warn"];
 if(c.conflicting_evidence||c.operational_state==="conflicting_evidence")return ["Conflicting evidence","warn"];
 if(c.verdict==="supported")return ["Supported","good"];
 if(c.verdict==="contradicted")return ["Contradicted","bad"];
 if(c.verdict==="unsupported")return ["Unsupported","warn"];
 if(c.operational_state==="insufficient_evidence")return ["Insufficient evidence","warn"];
 if(c.operational_state==="processing_error")return ["Model error","warn"];
 if(c.operational_state==="non_checkable")return ["Not checkable","neutral"];
 return ["No decision","neutral"];
}
export const flagged = c => ["Contradicted","Unsupported","Conflicting evidence","Insufficient evidence"].includes(claimStatus(c)[0]);
export function segments(answer,claims){
 const chars=Array.from(answer), usable=[];
 for(const claim of claims)for(const span of claim.source_spans??[]){
  if(Number.isInteger(span.start)&&Number.isInteger(span.end)&&span.start>=0&&span.end<=chars.length&&span.end>span.start)
   usable.push({start:span.start,end:span.end,claim});
 }
 const bounds=[...new Set([0,chars.length,...usable.flatMap(s=>[s.start,s.end])])].sort((a,b)=>a-b);
 return bounds.slice(0,-1).map((start,i)=>({start,text:chars.slice(start,bounds[i+1]).join(""),
  claims:[...new Set(usable.filter(s=>s.start<=start&&s.end>=bounds[i+1]).map(s=>s.claim))]}));
}
