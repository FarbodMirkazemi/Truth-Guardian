"use client";
import { createContext, useContext, useState } from 'react';
const Context = createContext(null);
export function AnalysisProvider({ children }) {
  const [draft, setDraft] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  return <Context.Provider value={{ draft, setDraft, analysis, setAnalysis }}>{children}</Context.Provider>;
}
export function useAnalysis() { return useContext(Context); }
