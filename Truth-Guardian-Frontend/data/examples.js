import { capitalDemo } from "./demo.mjs";
import peacock from "./peacock.json";
import peacockInput from "./peacock-input.json";

function illustrative(id, answer, claimVerdict, source, risk, explanation) {
  return {
    sample_id: id,
    original_answer: answer,
    risk_score: risk,
    verdict: risk === null ? null : "not_flagged",
    reason: risk === null ? "no_valid_claim_score" : null,
    claims: [{
      claim_id: id + "-1",
      claim_text: answer,
      verdict: claimVerdict,
      source_spans: [{ start: 0, end: Array.from(answer).length }],
      operational_state: risk === null ? "insufficient_evidence" : "provisional",
      explanation,
      evidence: risk === null ? [] : [{ candidate_id: id + "-source", evidence_ids: ["Visitor guide"], text: source }],
    }],
  };
}

const museumGuide = "Weekday opening hours: 10 a.m. to 5 p.m.";
const courseGuide = "Participants complete four modules and a final quiz.";

export const examples = [
  capitalDemo,
  {
    id: "peacock",
    title: "Peacock symbolism",
    description: "Trace claims about beauty, protection, and religious symbolism back to the original source.",
    type: "Saved benchmark example",
    question: peacockInput.question,
    reference: peacockInput.reference_context,
    result: peacock,
  },
  {
    id: "museum",
    title: "Museum opening hours",
    description: "Check the closing time against the visitor guide.",
    type: "Illustrative example",
    question: "When does the museum close on weekdays?",
    reference: museumGuide,
    result: illustrative("museum", "The museum closes at 5 p.m. on weekdays.", "supported",
      museumGuide, 0.08, "The visitor guide lists the same weekday closing time."),
  },
  {
    id: "certificate",
    title: "Course completion certificate",
    description: "See what happens when the source provides no evidence for a claim.",
    type: "Illustrative example",
    question: "Does the course award a certificate?",
    reference: courseGuide,
    result: illustrative("certificate", "Participants receive a certificate.", null, courseGuide,
      null, "The course guide describes the coursework. It gives no information about certificates."),
  },
];
