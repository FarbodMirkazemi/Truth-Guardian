const question = "What is the capital of Australia?";
const statements = [
  "The capital of Australia is Sydney.",
  "Canberra is in the Australian Capital Territory.",
  "Canberra hosts more than one million visitors each month.",
];

const source = {
  id: "act-government",
  name: "ACT Government",
  text: "Canberra is Australia’s national capital. It is located in the Australian Capital Territory.",
  url: "https://www.cmtedd.act.gov.au/__data/assets/pdf_file/0016/1134502/ACT-Australian-Dollar-Domestic-Debt-Issuance-Programme.pdf#page=16",
  note: "Paraphrase of the ACT Government’s territory overview",
};
const answer = statements.join(" ");
const evidence = {
  candidate_id: source.id,
  evidence_ids: [source.name],
  text: source.text,
  source_id: source.id,
};

const claims = [
  {
    verdict: "contradicted",
    explanation: "The reference identifies Canberra as the national capital, which contradicts the answer’s claim about Sydney.",
    evidence: [evidence],
    correction: "The capital of Australia is Canberra.",
  },
  {
    verdict: "supported",
    explanation: "The reference places Canberra in the Australian Capital Territory.",
    evidence: [evidence],
  },
  {
    verdict: "unsupported",
    explanation: "The available reference has no monthly visitor statistics. The figure cannot be verified from this evidence.",
    evidence: [],
    correction: "Omit the visitor estimate unless you have a source for the figure.",
  },
].map((claim, index) => {
  const text = statements[index];
  const start = answer.indexOf(text);
  return {
    ...claim,
    claim_id: "capital-" + (index + 1),
    claim_text: text,
    source_spans: [{ start, end: start + text.length }],
  };
});

export const capitalDemo = {
  id: "capital",
  title: "Australia’s capital",
  description: "Follow a mixed-quality answer from its source to a corrected, cited response.",
  type: "Illustrative example",
  question,
  sources: [source],
  activity: [
    { title: "Retrieve reference", detail: "The ACT Government overview provides the country’s capital and its location." },
    { title: "Draft answer", detail: "The sample answer names Sydney and adds a visitor estimate." },
    { title: "Review claims", detail: "One claim is contradicted, one is supported, and one lacks evidence." },
    { title: "Prepare correction", detail: "The correction names Canberra and drops the unsourced estimate." },
  ],
  correction: {
    text: "The capital of Australia is Canberra. It is located in the Australian Capital Territory.",
    sourceIds: [source.id],
  },
  result: {
    sample_id: "capital",
    original_answer: answer,
    risk_score: 0.88,
    verdict: "hallucination_flagged",
    claims,
  },
};

function matchesQuestion(value) {
  const normalize = (text) => text.trim().toLowerCase().replace(/\?$/, "").trim();
  return normalize(value) === normalize(capitalDemo.question);
}

function matchesSources(references) {
  return references.length === capitalDemo.sources.length &&
    references.every((reference, index) => reference.text.trim() === capitalDemo.sources[index].text);
}

export function demoAnswer(question, references) {
  if (!matchesQuestion(question) || (references.length && !matchesSources(references))) return null;
  return { question: capitalDemo.question, answer: capitalDemo.result.original_answer, references: capitalDemo.sources };
}

export function demoResult({ question, answer }, references) {
  return matchesQuestion(question) && answer.trim() === capitalDemo.result.original_answer && matchesSources(references)
    ? capitalDemo.id
    : null;
}
