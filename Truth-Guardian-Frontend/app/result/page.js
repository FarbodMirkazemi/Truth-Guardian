import Link from "next/link";
import { examples } from "../../data/examples";
import LiveResult from "./live";
import Review from "./review";

export default async function Result({ searchParams }) {
  const { example: id, live } = await searchParams;
  const example = examples.find((item) => item.id === id);
  return (
    <main className="content">
      <Link className="back" href="/"><span aria-hidden="true">&larr;</span> Return to workspace</Link>
      {live ? <LiveResult id={live} /> : example ? <Review key={example.id} example={example} /> : (
        <>
          <h1>No result available</h1>
          <p className="intro">Choose an example to explore its review.</p>
          <Link className="glass-button" href="/examples">Browse examples</Link>
        </>
      )}
    </main>
  );
}
