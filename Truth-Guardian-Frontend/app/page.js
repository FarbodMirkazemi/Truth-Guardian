import Workspace from "./workspace";

export default async function Home({ searchParams }) {
  const params = await searchParams;
  const fresh = params.new === "1";
  return (
    <main className="home">
      <h1 className="sr">Analyze an AI response</h1>
      <Workspace key={fresh ? "fresh" : "preview"} fresh={fresh} />
    </main>
  );
}
