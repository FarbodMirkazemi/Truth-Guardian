"""D02 - Data cleaning: standardise columns, repair/validate hallucination spans, de-duplicate, split.

Golden rule: the gold hallucination spans are *character offsets into the AI answer*.
Therefore every text edit below is offset-aware and the result is verified (`output[start:end] == span.text`).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings

log = logging.getLogger("truth_guardian")

CONFLICT, BASELESS = "conflict", "baseless"
_DROP_CHARS = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}  # zero-width characters
_REFUSAL = re.compile(
    r"(unable to answer|cannot answer|can't answer|not possible to answer|no (relevant )?information (is )?(provided|available)|"
    r"i('m| am) sorry,? (but )?i (cannot|can't|am unable)|awaiting further instructions|based on (the )?given passages.{0,40}(not|no))",
    re.I,
)


# ------------------------------------------------------------------ helpers
def parse_spans(x: Any) -> list[dict]:
    """hallucination_labels can be a JSON string (csv/parquet), a list (jsonl) or empty."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return []
        try:
            x = json.loads(x)
        except json.JSONDecodeError:
            return []
    return [dict(s) for s in x] if isinstance(x, list) else []


def span_kind(label_type: str) -> str:
    return CONFLICT if "conflict" in str(label_type).lower() else BASELESS


def clean_text_with_offsets(text: str, spans: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Normalise whitespace/invisible chars of `text` and remap `spans` accordingly (offset-preserving)."""
    spans = spans or []
    needs = text != text.strip() or "\u00a0" in text or any(c in text for c in _DROP_CHARS)
    if not needs:
        return text, spans
    new, idx_map = [], [0] * (len(text) + 1)
    for i, ch in enumerate(text):
        idx_map[i] = len(new)
        if ch in _DROP_CHARS:
            continue
        new.append(" " if ch == "\u00a0" else ch)
    idx_map[len(text)] = len(new)
    joined = "".join(new)
    lead = len(joined) - len(joined.lstrip())
    joined = joined.strip()
    out = []
    for s in spans:
        s = dict(s)
        a = min(max(idx_map[min(int(s["start"]), len(text))] - lead, 0), len(joined))
        b = min(max(idx_map[min(int(s["end"]), len(text))] - lead, 0), len(joined))
        s["start"], s["end"], s["text"] = a, b, joined[a:b]
        if b > a:
            out.append(s)
    return joined, out


def validate_spans(output: str, spans: list[dict]) -> tuple[list[dict], int, int]:
    """Return (valid_spans, n_repaired, n_dropped). Re-locates a span by text search if offsets are off."""
    ok, repaired, dropped = [], 0, 0
    for s in spans:
        a, b = int(s.get("start", -1)), int(s.get("end", -1))
        if 0 <= a < b <= len(output) and output[a:b] == s.get("text"):
            ok.append(s)
            continue
        t = s.get("text") or ""
        pos = output.find(t) if t else -1
        if pos >= 0:
            s = dict(s, start=pos, end=pos + len(t))
            ok.append(s)
            repaired += 1
        else:
            dropped += 1
    return ok, repaired, dropped


def _flag_from_row(row: dict, name: str):
    """processed flags may be a nested dict column, or flattened 'hallucination_labels_processed.<name>'."""
    nested = row.get("hallucination_labels_processed")
    if isinstance(nested, dict) and name in nested:
        return nested[name]
    if isinstance(nested, str) and nested.strip().startswith("{"):
        try:
            return json.loads(nested).get(name)
        except json.JSONDecodeError:
            pass
    return row.get(f"hallucination_labels_processed.{name}")


# ------------------------------------------------------------------ main cleaning
def standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to canonical columns and make sure every required column exists."""
    df = df.copy()
    df = df.rename(columns={"query": "question", "id": "sample_id"})
    if "sample_id" not in df:
        df["sample_id"] = np.arange(len(df)).astype(str)
    df["sample_id"] = df["sample_id"].astype(str)
    for col in ("question", "context", "output"):
        if col not in df:
            raise KeyError(f"Required column '{col}' not found. Columns: {list(df.columns)}")
        df[col] = df[col].fillna("").astype(str)
    for col, default in (("task_type", "unknown"), ("model", "unknown"), ("quality", "good")):
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)
    if "temperature" not in df:
        df["temperature"] = np.nan
    return df


def clean_dataframe(df: pd.DataFrame, split: str, cfg: Settings) -> tuple[pd.DataFrame, dict]:
    """Full D02 cleaning of one split. Returns (clean_df, log_dict)."""
    df = standardise(df)
    n0 = len(df)
    lg: dict[str, Any] = {"split": split, "rows_raw": n0}

    # 1) missing / empty
    empty = (df["context"].str.strip() == "") | (df["output"].str.strip() == "")
    lg["dropped_empty_context_or_output"] = int(empty.sum())
    df = df[~empty].reset_index(drop=True)

    # 2) text normalisation + offset-aware span handling
    rows, repaired_total, dropped_total, ws_fixed = [], 0, 0, 0
    flag_mismatch = 0
    for row in df.to_dict("records"):
        spans = parse_spans(row.get("hallucination_labels"))
        raw_out = row["output"]
        out, spans = clean_text_with_offsets(raw_out, spans)
        ws_fixed += int(out != raw_out)
        spans, rep, drp = validate_spans(out, spans)
        repaired_total += rep
        dropped_total += drp
        spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
        kinds = [span_kind(s.get("label_type", "")) for s in spans]
        n_conf, n_base = kinds.count(CONFLICT), kinds.count(BASELESS)
        # consistency with the dataset's own processed flags (when present)
        fc, fb = _flag_from_row(row, "evident_conflict"), _flag_from_row(row, "baseless_info")
        if fc is not None and fb is not None and not (pd.isna(fc) or pd.isna(fb)):
            if (int(fc) > 0) != (n_conf > 0) or (int(fb) > 0) != (n_base > 0):
                flag_mismatch += 1
        ctx, _ = clean_text_with_offsets(row["context"])
        q, _ = clean_text_with_offsets(row["question"])
        refusal = row["quality"] == "incorrect_refusal" or bool(_REFUSAL.search(out) and len(out.split()) < 25)
        rows.append({
            "sample_id": row["sample_id"], "split": split, "task_type": row["task_type"], "model": row["model"],
            "temperature": row["temperature"], "quality": row["quality"],
            "question": q, "context": ctx, "output": out,
            "hallucination_spans": spans,
            "n_spans": len(spans), "n_conflict_spans": n_conf, "n_baseless_spans": n_base,
            "is_hallucinated": int(len(spans) > 0),
            "hallucination_type": "both" if n_conf and n_base else "conflict" if n_conf else "baseless" if n_base else "none",
            "is_refusal": int(refusal), "is_truncated": int(row["quality"] == "truncated"),
            "context_n_words": len(ctx.split()), "output_n_words": len(out.split()),
        })
    out_df = pd.DataFrame(rows)
    lg.update(texts_normalised=ws_fixed, spans_repaired=repaired_total, spans_dropped=dropped_total,
              label_flag_mismatch_with_source=flag_mismatch)

    # 3) duplicates on (context, output)
    dup_mask = out_df.duplicated(["context", "output"], keep="first")
    grp = out_df[out_df.duplicated(["context", "output"], keep=False)].groupby(["context", "output"])["is_hallucinated"].nunique()
    lg["exact_duplicate_rows"] = int(dup_mask.sum())
    lg["duplicate_groups_with_conflicting_labels"] = int((grp > 1).sum())
    if cfg.drop_exact_duplicates:
        out_df = out_df[~dup_mask].reset_index(drop=True)
    lg["duplicates_dropped"] = int(dup_mask.sum()) if cfg.drop_exact_duplicates else 0

    # 4) optional low-quality filter
    if cfg.drop_low_quality:
        bad = out_df["quality"].isin(["incorrect_refusal", "truncated"])
        lg["low_quality_dropped"] = int(bad.sum())
        out_df = out_df[~bad].reset_index(drop=True)

    lg["rows_clean"] = len(out_df)
    # 5) final integrity check: every span must still point to its text
    bad_spans = sum(1 for o, sp in zip(out_df["output"], out_df["hallucination_spans"])
                    for s in sp if o[s["start"]:s["end"]] != s["text"])
    assert bad_spans == 0, f"{bad_spans} spans lost alignment after cleaning"
    lg["span_alignment_verified"] = True
    return out_df, lg


# ------------------------------------------------------------------ splitting
def context_group_ids(contexts: pd.Series) -> np.ndarray:
    """Stable integer group id per distinct context (same document => same group)."""
    h = contexts.map(lambda c: hashlib.md5(c.encode("utf-8")).hexdigest())
    return pd.factorize(h)[0]


def make_validation_split(train: pd.DataFrame, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a validation set out of train **grouped by context**.

    RAGTruth has 6 LLM answers for every source document; a random row split would leak the same
    document into train and validation. Stratified on task_type x label.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = max(2, int(round(1 / cfg.val_fraction)))
    groups = context_group_ids(train["context"])
    strat = train["task_type"] + "|" + train["is_hallucinated"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
    _, val_idx = next(sgkf.split(train, strat, groups))
    mask = np.zeros(len(train), dtype=bool)
    mask[val_idx] = True
    tr, va = train[~mask].reset_index(drop=True).copy(), train[mask].reset_index(drop=True).copy()
    va["split"] = "val"
    assert not (set(tr["context"]) & set(va["context"])), "context leakage between train and val!"
    return tr, va
