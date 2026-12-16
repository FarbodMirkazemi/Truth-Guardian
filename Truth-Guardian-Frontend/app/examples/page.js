import Link from "next/link";
import { examples } from "../../data/examples";
import { verdict } from "../../data/verdict.mjs";

export default function Examples() {
  return (
    <main className="content">
      <h1>Example library</h1>
      <p className="intro">Explore response decisions, flagged claims, and the evidence behind them.</p>
      <div className="cards example-library">
        {examples.map((example) => {
          const [label, tone] = verdict(example.result);
          return (
            <article className="panel example" key={example.id}>
              <span className="eyebrow">{example.type}</span>
              <h2>{example.title}</h2>
              <p className="muted">{example.description}</p>
              <span className={"pill " + tone}>{label}</span>
              <Link className="glass-button" href={"/result?example=" + example.id}
                aria-label={"View example " + example.title}>View example <span aria-hidden="true">→</span></Link>
            </article>
          );
        })}
      </div>
    </main>
  );
}
