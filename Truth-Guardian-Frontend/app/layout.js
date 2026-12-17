import Link from "next/link";
import { AnalysisProvider } from "./analysis-state";
import Header from "./header";
import "./style.css";

export const metadata = {
  metadataBase: new URL(process.env.TG_PUBLIC_URL || "http://127.0.0.1:3000"),
  title: "Truth Guardian",
  description: "Review AI responses against source evidence.",
  icons: {
    icon: [{ url: "/favicon.ico", sizes: "any" }, { url: "/branding/favicon-32.png", sizes: "32x32", type: "image/png" }],
    apple: "/branding/app-icon.png",
  },
  openGraph: {
    title: "Truth Guardian",
    description: "Evidence-relative analysis of AI responses against supplied references.",
    type: "website",
    images: [{ url: "/branding/k12-wordmark-light.png", width: 4096, height: 1059, alt: "Truth Guardian" }],
  },
  twitter: { card: "summary", title: "Truth Guardian", description: "Evidence-relative AI response analysis.", images: ["/branding/app-icon.png"] },
};

export default function Layout({ children }) {
  return (
    <html lang="en">
      <body>
        <div className="backdrop" aria-hidden="true">
          <div className="wave wave-top" />
          <div className="wave wave-bottom" />
        </div>
        <AnalysisProvider><Header />
        {children}</AnalysisProvider>
        <footer className="site-footer">
          <span className="tagline">Evidence-based verification</span>
          <nav aria-label="More about Truth Guardian">
            <Link href="/examples">Examples</Link>
            <Link href="/about">About</Link>
          </nav>
        </footer>
      </body>
    </html>
  );
}
