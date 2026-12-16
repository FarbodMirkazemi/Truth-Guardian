"""Explicit adapter:never claims old envelope compatibility or invents calibrated confidence."""
def legacy_claim_view(result):
 return {'schema_version':'wp3.1-claim-compat/1','source_schema':result['schema_version'],'response_decision':result['decision'],'claims':[{k:c[k] for k in ['claim_id','verdict','evidence','confidence','risk_score']} for c in result['claims']],'warnings':['Evidence confidence is NLI-based and uncalibrated.','This is not the unchanged upstream1.0.0 envelope.']}
