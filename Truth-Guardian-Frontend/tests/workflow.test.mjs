import test from "node:test";
import assert from "node:assert/strict";
import { capitalDemo, demoAnswer, demoResult } from "../data/demo.mjs";
import { flagged, segments } from "../data/claims.mjs";
import { verdict } from "../data/verdict.mjs";

test("the guided question generates a matched, reviewable sample", () => {
  const draft = demoAnswer("  WHAT IS THE CAPITAL OF AUSTRALIA? ", []);
  assert.equal(draft.question, capitalDemo.question);
  assert.equal(draft.answer, capitalDemo.result.original_answer);
  assert.equal(demoResult(draft, draft.references), "capital");
});

test("custom input and changed demo content never receive the saved verdict", () => {
  const draft = demoAnswer(capitalDemo.question, []);
  const custom = [{ text: "My own notes." }];
  assert.equal(demoAnswer("What is the capital of Canada?", []), null);
  assert.equal(demoAnswer(draft.question, custom), null);
  assert.equal(demoResult(draft, []), null);
  assert.equal(demoResult(draft, custom), null);
  assert.equal(demoResult(draft, [...draft.references, ...custom]), null);
  assert.equal(demoResult({ ...draft, answer: "Canberra." }, draft.references), null);
  assert.equal(demoResult({ ...draft, question: "What is the capital of Canada?" }, draft.references), null);
});

test("the review links the correction and flagged claims to the fixture evidence", () => {
  const { result, sources, correction } = capitalDemo;
  assert.deepEqual(verdict(result), ["Hallucinated", "bad"]);
  assert.deepEqual(result.claims.filter(flagged).map(({ verdict }) => verdict), ["contradicted", "unsupported"]);
  const pieces = segments(result.original_answer, result.claims);
  assert.equal(pieces.map(({ text }) => text).join(""), result.original_answer);
  assert.equal(pieces.find(({ text }) => text.includes("Sydney")).claims[0].evidence[0].text, sources[0].text);
  assert.equal(result.claims[2].evidence.length, 0);
  assert.deepEqual(correction.sourceIds, [sources[0].id]);
  assert.match(correction.text, /Canberra/);
  assert.doesNotMatch(correction.text, /Sydney|million/);
});

test("a negative threshold decision alone does not establish grounding", () => {
  assert.equal(verdict({ verdict: "not_flagged", claims: [{ verdict: "supported" }] })[0], "Grounded");
  assert.equal(verdict({ verdict: "not_flagged", claims: [{ verdict: null }] })[0], "No hallucination flagged");
  assert.equal(verdict({ verdict: null, claims: [] })[0], "No decision");
});
