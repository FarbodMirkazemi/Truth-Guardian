"""D02 - Exploratory Data Analysis: tables + figures + an auto-generated markdown report."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import md_table


def raw_profile(df: pd.DataFrame) -> dict:
    """Missing / empty / dtype profile of a raw split (before any cleaning)."""
    obj = df.select_dtypes(exclude="number")
    empty = {c: int((df[c].astype(str).str.strip() == "").sum()) for c in obj.columns if df[c].map(lambda v: isinstance(v, str)).all()}
    return {"rows": len(df), "columns": list(df.columns), "null_cells": int(df.isna().sum().sum()),
            "empty_string_cells": {c: n for c, n in empty.items() if n}}


def span_table(clean: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split, df in clean.items():
        c = Counter()
        imp = Counter()
        for sp in df["hallucination_spans"]:
            for s in sp:
                c[s.get("label_type", "?")] += 1
                imp[s.get("label_type", "?")] += int(bool(s.get("implicit_true")))
        for k, v in c.items():
            rows.append({"split": split, "label_type": k, "n_spans": v, "implicit_true_share": imp[k] / v})
    return pd.DataFrame(rows)


def _bar_group(ax, pivot: pd.DataFrame, title: str, ylabel: str):
    pivot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)


def make_figures(clean: dict[str, pd.DataFrame], fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    allc = pd.concat(clean.values(), ignore_index=True)
    names = []

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    _bar_group(axes[0], allc.pivot_table(index="task_type", columns="split", values="is_hallucinated", aggfunc="mean"),
               "Hallucination rate by task and split", "share of hallucinated responses")
    _bar_group(axes[1], allc.pivot_table(index="model", columns="task_type", values="is_hallucinated", aggfunc="mean"),
               "Hallucination rate by LLM and task", "share of hallucinated responses")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_hallucination_rates.png", dpi=130); plt.close(fig)
    names.append("eda_hallucination_rates.png")

    st = span_table(clean)
    if len(st):
        fig, ax = plt.subplots(figsize=(7, 4))
        _bar_group(ax, st.pivot_table(index="label_type", columns="split", values="n_spans", aggfunc="sum"),
                   "Gold hallucination spans by type", "# spans")
        fig.tight_layout(); fig.savefig(fig_dir / "eda_span_types.png", dpi=130); plt.close(fig)
        names.append("eda_span_types.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, ttl in zip(axes, ("context_n_words", "output_n_words"), ("Context length (words)", "AI answer length (words)")):
        data = [allc.loc[allc.task_type == t, col].clip(upper=allc[col].quantile(0.99)) for t in sorted(allc.task_type.unique())]
        ax.boxplot(data, tick_labels=sorted(allc.task_type.unique()), showfliers=False)
        ax.set_title(ttl); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "eda_lengths.png", dpi=130); plt.close(fig)
    names.append("eda_lengths.png")

    h = allc[allc.is_hallucinated == 1]
    if len(h):
        fig, ax = plt.subplots(figsize=(6, 4))
        h["n_spans"].clip(upper=8).value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title("# gold spans per hallucinated response (8 = 8+)"); ax.set_xlabel("# spans"); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "eda_spans_per_response.png", dpi=130); plt.close(fig)
        names.append("eda_spans_per_response.png")
    return names


def write_report(path: Path, profiles: dict, logs: dict, clean: dict[str, pd.DataFrame], figures: list[str]) -> None:
    L = ["# D02 - EDA & Cleaning Report (auto-generated)", ""]
    L += ["## 1. Raw data profile", ""]
    L.append(md_table(pd.DataFrame([{"split": k, "rows": v["rows"], "n_columns": len(v["columns"]), "null_cells": v["null_cells"],
                                     "empty_string_cells": sum(v["empty_string_cells"].values())} for k, v in profiles.items()])))
    log_df = pd.DataFrame(logs).drop(index="split", errors="ignore").fillna("-")
    log_df.insert(0, "step", log_df.index)
    L += ["", "## 2. Cleaning log (per split)", "", md_table(log_df.reset_index(drop=True)),
          "", "`val` is carved out of train (grouped by context), so it has no raw/cleaning counts of its own.", ""]
    allc = pd.concat(clean.values(), ignore_index=True)

    L += ["", "## 3. Label distribution (response level)", ""]
    t = allc.groupby("split").agg(rows=("sample_id", "size"), hallucinated=("is_hallucinated", "sum"),
                                  rate=("is_hallucinated", "mean")).reset_index()
    L.append(md_table(t))
    L += ["", "By task type x split (hallucination rate):", "",
          md_table(allc.pivot_table(index="task_type", columns="split", values="is_hallucinated", aggfunc="mean").reset_index())]
    L += ["", "By LLM x task (hallucination rate):", "",
          md_table(allc.pivot_table(index="model", columns="task_type", values="is_hallucinated", aggfunc="mean").reset_index())]
    L += ["", "Hallucination type (share of all responses):", "",
          md_table(pd.crosstab(allc["split"], allc["hallucination_type"], normalize="index").reset_index())]

    L += ["", "## 4. Gold span types", "", md_table(span_table(clean))]
    L += ["", "`implicit_true_share` = share of spans the annotators judged probably-true-but-unsupported (subtle baseless info). "
              "They are *unsupported* by the documents but not factually wrong - Person 2/3 may want to treat them separately.", ""]

    L += ["## 5. Text lengths (words)", ""]
    ln = allc.groupby("task_type").agg(
        context_mean=("context_n_words", "mean"), context_median=("context_n_words", "median"),
        context_p95=("context_n_words", lambda x: x.quantile(.95)), context_max=("context_n_words", "max"),
        answer_mean=("output_n_words", "mean"), answer_median=("output_n_words", "median"),
        answer_p95=("output_n_words", lambda x: x.quantile(.95)), answer_max=("output_n_words", "max")).round(0).reset_index()
    L.append(md_table(ln))

    L += ["", "## 6. Quality flags", "",
          md_table(allc.groupby("split")[["is_refusal", "is_truncated"]].sum().reset_index()), ""]

    tr, te = allc[allc.split == "train"], allc[allc.split == "test"]
    notes = []
    if len(tr) and len(te):
        d = te.is_hallucinated.mean() - tr.is_hallucinated.mean()
        if abs(d) > 0.05:
            notes.append(f"**Distribution shift:** hallucination rate is {tr.is_hallucinated.mean():.1%} in train vs "
                         f"{te.is_hallucinated.mean():.1%} in test. Thresholds / calibration tuned on train will not transfer blindly - "
                         "tune on the validation split and report test separately.")
    notes.append("**Grouped split:** every source document appears with 6 different LLM answers, so validation was carved out of train "
                 "by *context group* (no document appears in both train and val).")
    notes.append("**Task imbalance:** Data2txt answers are hallucinated far more often than QA/Summary answers - report metrics per task, "
                 "not only globally.")
    L += ["## 7. Findings & warnings", ""] + [f"- {n}" for n in notes] + ["", "## 8. Figures", ""]
    L += [f"![{f}](figures/{f})" for f in figures]
    path.write_text("\n".join(L), encoding="utf-8")
