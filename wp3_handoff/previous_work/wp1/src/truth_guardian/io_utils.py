"""Format-agnostic reading/writing (parquet / csv / tsv / json / jsonl) + JSONL helpers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

log = logging.getLogger("truth_guardian")

SUPPORTED = {".parquet", ".csv", ".tsv", ".json", ".jsonl", ".ndjson"}


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def read_table(path: str | Path) -> pd.DataFrame:
    """Read any supported tabular file into a DataFrame (format decided by extension)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, dtype=False, convert_dates=False)
    if ext == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file type: {path.name} (supported: {sorted(SUPPORTED)})")


def discover_raw_files(raw_dir: str | Path) -> dict[str, Path]:
    """Map split name -> file by looking at file names (train / val|valid|dev / test)."""
    found: dict[str, Path] = {}
    for p in sorted(Path(raw_dir).iterdir()):
        if p.suffix.lower() not in SUPPORTED:
            continue
        n = p.name.lower()
        if "train" in n:
            found["train"] = p
        elif any(k in n for k in ("valid", "val-", "val_", "dev")) or n.startswith("val"):
            found["val"] = p
        elif "test" in n:
            found["test"] = p
    return found


def _jsonable(v):
    if isinstance(v, (list, dict, tuple, np.ndarray)):
        return json.dumps(v.tolist() if isinstance(v, np.ndarray) else v, ensure_ascii=False)
    return v


def write_table(df: pd.DataFrame, stem: str | Path, formats: Iterable[str] = ("csv", "jsonl", "parquet")) -> list[Path]:
    """Write a DataFrame in several formats. Nested columns are JSON-encoded for csv/parquet."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = stem.with_suffix(f".{fmt}")
        if fmt == "jsonl":
            df.to_json(out, orient="records", lines=True, force_ascii=False)
        else:
            flat = df.copy()
            for c in flat.columns:
                if flat[c].map(lambda v: isinstance(v, (list, dict, tuple, np.ndarray))).any():
                    flat[c] = flat[c].map(_jsonable)
            if fmt == "csv":
                flat.to_csv(out, index=False)
            elif fmt == "parquet":
                try:
                    flat.to_parquet(out, index=False)
                except ImportError:
                    log.warning("pyarrow missing -> skipped %s", out.name)
                    continue
            else:
                raise ValueError(fmt)
        written.append(out)
    return written


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Tiny markdown-table renderer (no `tabulate` dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row.tolist():
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else str(int(v)) if float(v).is_integer() else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read_clean(processed_dir: str | Path, split: str) -> pd.DataFrame:
    """Load a cleaned split written by step02 (prefers jsonl -> parquet -> csv) with spans parsed back to lists."""
    from .cleaning import parse_spans
    base = Path(processed_dir) / f"{split}_clean"
    for ext in (".jsonl", ".parquet", ".csv"):
        f = base.with_suffix(ext)
        if f.exists():
            df = read_table(f)
            df["sample_id"] = df["sample_id"].astype(str)
            df["hallucination_spans"] = df["hallucination_spans"].map(parse_spans)
            return df
    raise FileNotFoundError(f"{base}.[jsonl|parquet|csv] not found - run step02 first")
