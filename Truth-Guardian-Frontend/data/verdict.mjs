export function verdict(result) {
  if (result.verdict === "hallucination_detected") return ["Hallucination detected", "bad"];
  if (result.verdict === "hallucination_not_detected") return ["No hallucination detected", "neutral"];
  if (result.verdict === "insufficient_evidence") return ["Insufficient evidence", "warn"];
  if (result.verdict === "hallucination_flagged") return ["Hallucinated", "bad"];
  if (result.verdict === "not_flagged") {
    return result.claims.length > 0 &&
      result.claims.every((claim) => claim.verdict === "supported" && !claim.conflicting_evidence && claim.operational_state !== "conflicting_evidence")
      ? ["Grounded", "good"]
      : ["No hallucination flagged", "neutral"];
  }
  return ["No decision", "warn"];
}
