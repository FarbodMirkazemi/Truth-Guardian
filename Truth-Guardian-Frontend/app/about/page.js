export default function About() {
  const steps = [
    ["Extract claims", "Identify factual statements in the response."],
    ["Find evidence", "Find relevant passages within user-supplied references; no external web retrieval."],
    ["Assess the response", "Combine Lettuce Large and Clean Hybrid scores with frozen equal weights."],
  ];
  const stats = [["2,672", "Historical responses"], ["81.3%", "Hallucination recall"], ["80.0%", "Hallucination F1"]];
  return (
    <main className="content">
      <h1>About Truth Guardian</h1>
      <p className="intro">Truth Guardian is an evidence-based AI response checker for iWISE Challenge 4.</p>
      <section className="panel about">
        <h2>How it works</h2>
        <div className="steps">
          {steps.map(([title, description]) => (
            <div key={title}><h3>{title}</h3><p className="muted">{description}</p></div>
          ))}
        </div>
      </section>
      <section className="panel about">
        <h2>Historical benchmark</h2>
        <p className="muted">Exposure-affected historical benchmark at threshold 0.502388896556772. Independent human-verified generalization remains unestablished. The fusion score is not a calibrated probability or guaranteed real-world accuracy.</p>
        <div className="stats">
          {stats.map(([value, label]) => <div key={label}><strong>{value}</strong><span>{label}</span></div>)}
        </div>
      </section>
    </main>
  );
}
