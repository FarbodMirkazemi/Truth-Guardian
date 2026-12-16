"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { capitalDemo, demoAnswer } from "../data/demo.mjs";
import { Arrow, Close, Paperclip, Pencil, Person, Plus, Sparkles } from "./icons";

import { useAnalysis } from "./analysis-state";
import { api, analysisRequest } from "../lib/api.mjs";
import { adaptAnalysis } from "../lib/adapter.mjs";

const preview = {
  question: capitalDemo.question,
  answer: "The capital of Australia is Sydney.",
};
const blank = { question: "", answer: "" };

function Message({ kind, label, value, editing, onEdit, onChange, onDone }) {
  const question = kind === "question";
  const Avatar = question ? Person : Sparkles;
  const fieldLabel = question ? "Question" : "AI response";
  return (
    <section className={`message message-${kind}`} aria-label={label}>
      <div className="avatar"><Avatar /></div>
      <div className="bubble">
        <h2>{label}</h2>
        {editing ? (
          <div className="message-editor">
            <textarea autoFocus aria-label={fieldLabel} value={value}
              placeholder={question ? "Enter your question." : "Paste the AI response."}
              rows={question ? 2 : 3} maxLength={question ? 4000 : 16000}
              onChange={(event) => onChange(event.target.value)} />
            <button type="button" className="glass-button compact" onClick={onDone}>Done</button>
          </div>
        ) : (
          <>
            <button type="button" className="icon-button edit" aria-label={`Edit ${fieldLabel}`}
              onClick={onEdit}><Pencil /></button>
            <p className={value ? "" : "muted"}>
              {value || (question ? "Enter your question." : "Paste the AI response.")}
            </p>
          </>
        )}
      </div>
    </section>
  );
}

export default function Workspace({ fresh }) {
  const router = useRouter();
  const { draft, setDraft, setAnalysis } = useAnalysis();
  const [values, setValues] = useState(fresh ? blank : (draft?.values ?? preview));
  const [editing, setEditing] = useState(fresh ? "question" : null);
  const [references, setReferences] = useState(fresh ? [] : (draft?.references ?? []));
  const [referenceText, setReferenceText] = useState("");
  const [referenceError, setReferenceError] = useState("");
  const [reading, setReading] = useState(false);
  const [status, setStatus] = useState("");
  const dialog = useRef(null);
  const nextId = useRef(Math.max(0, ...references.map(r => Number(r.id) || 0)) + 1);
  const [pending, setPending] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const flight = useRef(null);
  useEffect(() => { if (fresh) setAnalysis(null); }, [fresh, setAnalysis]);
  useEffect(() => { setDraft({ values, references }); }, [values, references, setDraft]);
  useEffect(() => () => flight.current?.abort(), []);
  useEffect(() => {
    let mounted = true;
    async function check() {
      try { await api('ready', { timeout: 5000 }); if (mounted) setStatus(current => current.startsWith('Backend:') ? '' : current); }
      catch (error) { if (mounted && !flight.current) setStatus('Backend: ' + error.message); }
    }
    check(); const timer = setInterval(check, 5000);
    return () => { mounted = false; clearInterval(timer); };
  }, []);
  useEffect(() => {
    if (!pending) return;
    const start = Date.now(); setElapsed(0);
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [pending]);
  const draftVersion = useRef(0);

  function reset() {
    flight.current?.abort();
    setAnalysis(null);
    draftVersion.current += 1;
    dialog.current.close();
    setValues(blank);
    setEditing("question");
    setReferences([]);
    setReferenceText("");
    setReferenceError("");
    setReading(false);
    setStatus("");
    nextId.current = 1;
    document.querySelector('textarea[aria-label="Question"]')?.focus();
  }

  function addReference(text, filename) {
    if (references.length >= 20) { setReferenceError("At most 20 references are supported."); return; }
    setAnalysis(null);
    const id = nextId.current++;
    setReferences((current) => [...current, { id, name: filename ?? `Reference ${id}`, text }]);
    setStatus("");
    setReferenceText("");
    setReferenceError("");
    dialog.current.close();
  }

  async function addFile(event) {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file) return;
    if (!/\.txt$/i.test(file.name)) {
      setReferenceError("Choose a .txt file.");
      return;
    }
    const version = draftVersion.current;
    setReading(true);
    setReferenceError("");
    try {
      if (file.size > 524288) { setReferenceError("The file exceeds the 512 KiB request limit."); return; }
      const text = await file.text();
      if (draftVersion.current !== version || !dialog.current.open) return;
      if (text.trim()) addReference(text, file.name);
      else setReferenceError("The file is empty.");
    } catch {
      if (draftVersion.current === version && dialog.current.open) {
        setReferenceError("This file could not be read.");
      }
    } finally {
      if (draftVersion.current === version) setReading(false);
    }
  }

  function generate() {
    if (!values.question.trim()) {
      setEditing("question");
      setStatus("Enter a question to generate an answer.");
      return;
    }
    const generated = demoAnswer(values.question, references);
    if (!generated) {
      setStatus("Live generation is unavailable. Try the Australia example to explore the full workflow.");
      return;
    }
    setAnalysis(null);
    setValues({ question: generated.question, answer: generated.answer });
    if (!references.length) setReferences(generated.references);
    setEditing(null);
    setStatus("Illustrative answer and reference ready for review.");
  }

  async function submit(event) {
    event.preventDefault();
    if (flight.current) return;
    let body;
    try { body = analysisRequest(values, references); }
    catch (error) { setStatus(error.message); return; }
    const snapshot = structuredClone({ values, references });
    const controller = new AbortController(); flight.current = controller;
    setAnalysis(null); setPending(true); setEditing(null); setStatus('');
    try {
      await api('health', { signal: controller.signal, timeout: 5000 });
      await api('ready', { signal: controller.signal, timeout: 5000 });
      const backend = await api('analyze', { body, signal: controller.signal });
      if (controller.signal.aborted) return;
      const result = adaptAnalysis(snapshot, backend);
      setAnalysis(result);
      router.push('/result?live=' + encodeURIComponent(result.id));
    } catch (error) { setStatus(error.message); }
    finally { flight.current = null; setPending(false); }
  }

  return (
    <>
      <form id="analysis-form" className="workspace" onSubmit={submit} onReset={(event) => {
        event.preventDefault();
        reset();
      }}>
        <fieldset disabled={pending} style={{ display: "contents" }}>
        {[["question", "You"], ["answer", "AI response"]].map(([kind, label]) => (
          <Message key={kind} kind={kind} label={label} value={values[kind]}
            editing={editing === kind} onEdit={() => setEditing(kind)}
            onChange={(value) => {
              setAnalysis(null);
              setValues((current) => ({ ...current, [kind]: value }));
              setStatus("");
            }}
            onDone={() => setEditing(null)} />
        ))}
        <div className="composer">
          <button type="button" className="glass-button add-reference" onClick={() => {
            setReferenceError("");
            dialog.current.showModal();
          }}><Plus />Add reference</button>
          {references.length > 0 && (
            <ul className="reference-list" aria-label="Added references">
              {references.map((reference) => (
                <li className="reference-chip" key={reference.id}>
                  <Paperclip /><span title={reference.name}>{reference.name}</span>
                  <button type="button" className="icon-button"
                    aria-label={`Remove reference ${reference.name}`}
                    onClick={() => {
                      setAnalysis(null);
                      setReferences((current) => current.filter(({ id }) => id !== reference.id));
                      setStatus("");
                    }}><Close /></button>
                </li>
              ))}
            </ul>
          )}
          <button className="glass-button primary" disabled={pending}><Arrow />{pending ? "Analyzing..." : "Analyze response"}</button>
        </div>
        <div className="workspace-meta">
          <div className="workspace-links">
            <button type="button" className="text-button" onClick={generate}>Generate answer</button>
            <Link href="/result?example=capital">Try an example <span aria-hidden="true">&nearr;</span></Link>
          </div>
          {status && <p role="status">{status}</p>}
        </div>
        </fieldset>
        {pending && <div className="workspace-meta"><p role="status">Analysis in progress - {elapsed}s elapsed, not an estimated completion time. Long references can take over a minute.</p><button className="text-button" type="button" onClick={() => flight.current?.abort()}>Stop waiting</button>
        </div>}
      </form>
      <dialog ref={dialog} className="reference-dialog" aria-labelledby="reference-title" onClose={() => {
        draftVersion.current += 1;
        setReading(false);
      }}>
        <div className="dialog-heading">
          <h2 id="reference-title">Add reference</h2>
          <button className="icon-button" aria-label="Close reference dialog" onClick={() => dialog.current.close()}><Close /></button>
        </div>
        <form onSubmit={(event) => {
          event.preventDefault();
          if (referenceText.trim()) addReference(referenceText);
        }}>
          <label htmlFor="reference-text">Reference text</label>
          <textarea id="reference-text" rows={6} value={referenceText}
            placeholder="Paste text from a source." onChange={(event) => setReferenceText(event.target.value)} />
          <div className="dialog-actions">
            <label className="glass-button upload">
              <Paperclip />Choose .txt file
              <input aria-label="Choose .txt file" type="file" accept=".txt,text/plain" disabled={reading} onChange={addFile} />
            </label>
            <button className="glass-button primary" disabled={!referenceText.trim() || reading}>Add text</button>
          </div>
          {referenceError && <p className="notice bad" role="alert">{referenceError}</p>}
        </form>
      </dialog>
    </>
  );
}
