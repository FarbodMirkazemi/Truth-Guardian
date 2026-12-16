"use client";

import { liveSegments } from "../../lib/adapter.mjs";
import { useState } from "react";
import { verdict } from "../../data/verdict.mjs";
import { claimStatus, flagged, segments } from "../../data/claims.mjs";

const views = [
  ["answer", "Answer review"],
  ["sources", "Retrieved sources"],
  ["activity", "Agent activity"],
];

export default function Review({ example }) {
  const { result } = example;
  const live = example.live === true;
  const [view, setView] = useState("answer");
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [chosen, setChosen] = useState(null);
  const all = result.claims;
  const flags = all.filter(live ? c => c.kind === "localization" : flagged);
  const visible = flaggedOnly ? flags : all;
  const selected = visible.find((claim) => claim.claim_id === chosen) ?? visible[0];
  const [status, tone] = verdict(result);
  const score = result.risk_score;
  const illustrative = example.type === "Illustrative example";
  const sources = example.sources ?? (example.reference ? [{
    id: "original-reference", name: "Original reference", text: example.reference,
  }] : []);

  return (
    <div className="report">
      <div className="report-heading">
        <span className="eyebrow result-type">{example.type}</span>
        <h1>{example.title}</h1>
        <p className="intro">{example.question}</p>
      </div>
      <dl className="report-summary" aria-label="Analysis overview">
        <div className="panel">
          <dt>Overall verdict</dt>
          <dd><span className={"pill " + tone}>{status}</span></dd>
        </div>
        <div className="panel">
          <dt>{live ? "Fusion model score" : "Hallucination risk"}</dt>
          <dd className="risk-value">{score === null ? "Unavailable" : <>{(score * 100).toFixed(1)} <small>/ 100</small></>}</dd>
          {score !== null && <dd><meter className="risk-meter" aria-label={live ? "Uncalibrated fusion model score" : "Hallucination risk"} min={0} max={1} value={score} /></dd>}
          {score !== null && <dd className="score-note">{live ? `Uncalibrated score × 100; raw threshold ${example.backend.threshold}. Not a probability.` : illustrative ? "Illustrative score" : "Historical raw score; not the final fusion model"}</dd>}
        </div>
        <div className="panel">
          <dt>{live ? "Suspect spans" : "Flagged claims"}</dt>
          <dd className="risk-value">{flags.length} <small>{live ? ` -  ${example.backend.claims?.length ?? 0} NLI claims` : `of ${all.length}`}</small></dd>
        </div>
      </dl>
      {live && <div className="notice"><p>{example.backend.status === "partial" ? "Partial evidence coverage. " : ""}A negative prediction does not verify factual truth. Lettuce spans and NLI claim assessments are separate from the fused response decision.</p><p>Model: {example.backend.model_version}  -  {example.backend.device}  -  Fusion score: {example.backend.score ?? "Unavailable"}  -  Decision: {example.backend.decision ?? "Abstained"}</p>{example.warnings.map((w, i) => <p key={i}>{w}</p>)}{example.backend.abstention_reasons?.map((w,i) => <p key={"a"+i}>{w}</p>)}</div>}
      {result.verdict === null && <p className="notice">No valid claim score was available for a response decision.</p>}
      <nav className="report-nav" aria-label="Analysis views">
        {views.map(([key, label]) => (
          <button type="button" key={key} aria-pressed={view === key} onClick={() => setView(key)}>{live && key === "sources" ? "Supplied references" : label}</button>
        ))}
      </nav>
      {view === "answer" && (
        <div className="grid review">
          <section className="panel">
            <h2>Original AI response</h2>
            <div className="filters" role="group" aria-label="Claim filter">
              <button type="button" aria-pressed={!flaggedOnly} onClick={() => setFlaggedOnly(false)}>{live ? "All annotations" : "All claims"} <span>{all.length}</span></button>
              <button type="button" aria-pressed={flaggedOnly} onClick={() => setFlaggedOnly(true)}>{live ? "Suspect spans" : "Flagged claims"} <span>{flags.length}</span></button>
            </div>
            <div className="answer">
              {(live ? liveSegments : segments)(result.original_answer, visible).map(({ start, text, claims }) => {
                if (!claims.length) return <span key={start}>{text}</span>;
                const active = claims.includes(selected);
                const marked = live ? (claims.find(c => c.kind === "localization") ?? (active ? selected : claims[0])) : (active ? selected : claims[0]);
                const [label, markTone] = claimStatus(marked);
                return (
                  <button type="button" key={start} className={"mark " + markTone}
                    aria-label={text + " (" + label + ")"} aria-pressed={active}
                    onClick={() => setChosen(claims[(claims.indexOf(selected) + 1) % claims.length].claim_id)}>
                    {text}
                  </button>
                );
              })}
            </div>
            <div className="legend">
              <span className="good">{live ? "NLI support" : "Supported"}</span><span className="bad">{live ? "NLI contradiction" : "Contradicted"}</span>
              <span className="warn">{live ? "Component suspicion / evidence concern" : "Evidence concern"}</span><span className="neutral">Other / no decision</span>
            </div>
          </section>
          <aside className="panel details">
            <h2>{live && selected?.kind === "localization" ? "Span details" : "Claim details"}</h2>
            {visible.length > 0 && (
              <div className="claimpicker" role="group" aria-label="Select a claim">
                {visible.map((claim) => {
                  const number = all.indexOf(claim) + 1;
                  return <button type="button" key={claim.claim_id} aria-label={(live ? "Annotation " : "Claim ") + number}
                    aria-pressed={selected === claim} onClick={() => setChosen(claim.claim_id)}>{number}</button>;
                })}
              </div>
            )}
            <div aria-live="polite">
              {selected ? <ClaimDetails claim={selected} sources={sources} live={live} /> : (
                <p className="muted">{flaggedOnly ? "No flagged claims to show." : "No claims to review."}</p>
              )}
            </div>
          </aside>
          <Correction correction={example.correction} sources={sources} illustrative={illustrative} live={live} />
        </div>
      )}
      {view === "sources" && (
        <section className="report-stack" aria-label={live ? "Supplied references" : "Retrieved sources"}>
          {sources.length ? sources.map((source) => (
            <article className="panel" key={source.id}>
              <h2>{source.name}</h2>
              {live && <p className="muted">Reference ID: {source.id}</p>}
              {source.note && <p className="muted">{source.note}</p>}
              <p className="inset reference-body">{source.text}</p>
              <SourceLink source={source} />
            </article>
          )) : <p className="panel muted">No references were supplied for this analysis.</p>}
        </section>
      )}
      {view === "activity" && (
        <section className="panel">
          <h2>{illustrative ? "Illustrative agent activity" : "Agent activity"}</h2>
          {live ? <div className="activity-list"><p>No agent traces are provided by this backend.</p><p>Analysis ID: {example.backend.analysis_id}</p><p>Model: {example.backend.model_version}  -  Device: {example.backend.device}</p><p>Processing: {example.backend.duration_seconds}s  -  Queue wait: {example.backend.queue_wait_seconds}s</p><p>Lettuce Large: {example.backend.component_scores?.lettuce_large ?? "Unavailable"}  -  Clean Hybrid: {example.backend.component_scores?.clean_hybrid ?? "Unavailable"}</p></div> : example.activity?.length ? (
            <ol className="activity-list">
              {example.activity.map(({ title, detail }, index) => (
                <li key={index}><h3>{title}</h3><p className="muted">{detail}</p></li>
              ))}
            </ol>
          ) : <p className="muted">No agent logs are available for this review.</p>}
        </section>
      )}
    </div>
  );
}

function SourceLink({ source }) {
  if (!source?.url || !/^https?:\/\//i.test(source.url)) return null;
  return <a className="source-link" href={source.url} target="_blank" rel="noreferrer">Open source <span aria-hidden="true">&nearr;</span></a>;
}

function Correction({ correction, sources, illustrative, live }) {
  const [copied, setCopied] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(correction.text);
      setCopied("Copied corrected answer.");
    } catch {
      setCopied("Copy is unavailable. Select the text to copy it.");
    }
  }

  return (
    <section className="panel correction">
      <div className="correction-heading">
        <h2>Corrected answer</h2>
        {correction && <button className="glass-button compact" type="button" onClick={copy}>Copy answer</button>}
      </div>
      {correction ? (
        <>
          {illustrative && <p className="muted correction-note">Illustrative, evidence-based correction</p>}
          <p className="inset reference-body">{correction.text}</p>
          <ul className="citation-list">
            {sources.filter((source) => correction.sourceIds.includes(source.id)).map((source) => (
              <li key={source.id}>{source.name} <SourceLink source={source} /></li>
            ))}
          </ul>
          {copied && <p className="notice" role="status">{copied}</p>}
        </>
      ) : <p className="muted correction-note">{live ? "Automatic correction is unavailable for live analyses. The inference backend does not generate answers." : "No corrected answer is available for this review."}</p>}
    </section>
  );
}

function ClaimDetails({ claim, sources, live }) {
  const [label, tone] = claimStatus(claim);
  return (
    <>
      <h3>{claim.kind === "localization" ? "Lettuce suspect span" : "Claim"}</h3>
      <p className="inset">{claim.claim_text}</p>
      <h3>{live ? "Component assessment" : "Verdict"}</h3>
      <span className={"pill " + tone}>{label}</span>
      {live && <p className="muted">{claim.kind === "localization" ? `Localization score: ${claim.localization_score}; no evidence alignment is supplied for this span.` : "Provisional NLI relationship to supplied evidence; not the fused response decision. NLI scores are uncalibrated."}</p>}
      <h3>Reason</h3>
      <p className="muted">{claim.explanation || "No explanation is available for this claim."}</p>
      <h3>Source evidence</h3>
      {claim.evidence?.length ? claim.evidence.map((evidence) => {
        const fields = [...new Set([evidence.field_path, ...(evidence.source_offsets ?? []).map((offset) => offset.field_path)].filter(Boolean))];
        return (
          <blockquote key={evidence.candidate_id} className="inset">
            {evidence.text}
            <footer>
              {evidence.evidence_ids.join(" / ")}
              {fields.map((field) => <div key={field}>Field: {field}</div>)}
              {live && <div>NLI: entailment {evidence.nli_scores?.entailment_score}, contradiction {evidence.nli_scores?.contradiction_score}, neutral {evidence.nli_scores?.neutral_score}</div>}
              {live ? (evidence.source_ids ?? []).map(id => <div key={id}>Reference: {sources.find(s => s.id === id)?.name ?? id} <SourceLink source={sources.find(s => s.id === id)} /></div>) : <SourceLink source={sources.find(s => s.id === evidence.source_id)} />}
            </footer>
          </blockquote>
        );
      }) : <p className="inset muted">No scored source evidence is available for this {claim.kind === "localization" ? "span" : "claim"}.</p>}
      {claim.correction && <><h3>Suggested fix</h3><p className="inset claim-fix">{claim.correction}</p></>}
    </>
  );
}
