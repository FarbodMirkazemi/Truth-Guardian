"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Header() {
  const home = usePathname() === "/";
  return (
    <header className="site-header">
      <Link className="brand" href="/"><picture><source media="(max-width: 380px)" srcSet="/branding/k12-symbol-dark.svg" width="44" height="44" /><img src="/branding/k12-wordmark-dark.svg" width="4958" height="1283" alt="Truth Guardian" fetchPriority="high" /></picture></Link>
      {home ? (
        <button className="glass-button new-analysis" type="reset" form="analysis-form">New analysis</button>
      ) : (
        <Link className="glass-button new-analysis" href="/?new=1">New analysis</Link>
      )}
    </header>
  );
}
