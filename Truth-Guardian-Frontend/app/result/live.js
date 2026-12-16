"use client";
import Link from 'next/link';
import { useAnalysis } from '../analysis-state';
import Review from './review';
export default function LiveResult({ id }) {
  const { analysis } = useAnalysis();
  if (!analysis || analysis.id !== id) return <><h1>No live result available</h1><p className="intro">Live results stay in memory and are cleared on refresh, new analysis, or editing. Return to the workspace to analyze your response.</p><Link className="glass-button" href="/">Return to workspace</Link></>;
  return <Review key={analysis.id} example={analysis} />;
}
