"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Header() {
  const home = usePathname() === "/";
  return (
    <header className="site-header">
      <Link className="brand" href="/"><picture><source media="(max-width: 380px)" srcSet="/branding/app-icon.png" /><img src="/branding/primary-horizontal-dark.png" width="680" height="170" alt="Truth Guardian" fetchPriority="high" /></picture></Link>
      {home ? (
        <button className="glass-button new-analysis" type="reset" form="analysis-form">New analysis</button>
      ) : (
        <Link className="glass-button new-analysis" href="/?new=1">New analysis</Link>
      )}
    </header>
  );
}
