"""Shared helpers for the real-retrieved source-conditioned ranker.

Dataset paths, ranking metrics and item metadata loading.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from reflective_mas_rec.paths import DATASETS, resolve_dataset_path


# ---------------------------------------------------------------------------
# Dataset registry: resolved through reflective_mas_rec.paths (single source of truth).
# ---------------------------------------------------------------------------
@dataclass
class DatasetPaths:
    key: str  # short name used in output dirs
    recall_input: Path  # outputs/<ds>/recall/eval_input/recall_eval_input.jsonl (hit-user test set)
    # outputs/<ds>/sasrec/top50_recall.jsonl (source order, no scores)
    sasrec_recall: Path
    items_parquet: Path  # <data_dir>/items.parquet
    train_traces: Optional[Path]  # outputs/<ds>/recall/traces/train_traces.jsonl


DATASET_KEYS = list(DATASETS)


def dataset(key: str) -> DatasetPaths:
    return DatasetPaths(
        key=key,
        recall_input=resolve_dataset_path(key, "RECALL_INPUT"),
        sasrec_recall=resolve_dataset_path(key, "TOP50"),
        items_parquet=resolve_dataset_path(key, "ITEMS_PARQUET"),
        train_traces=resolve_dataset_path(key, "RECALL_TRAIN_TRACES"),
    )


# ---------------------------------------------------------------------------
# Metrics -- mirror reflective_mas_rec/evaluation/metrics.py (single positive).
# All are a function of the positive's 1-indexed rank.
# ---------------------------------------------------------------------------
def hr_at_k(rank: int, k: int) -> float:
    return 1.0 if (rank is not None and rank <= k) else 0.0


def ndcg_at_k(rank: int, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def mrr(rank: int) -> float:
    return 1.0 / rank if rank else 0.0


def metrics_from_rank(rank: int) -> Dict[str, float]:
    return {
        "hr@1": hr_at_k(rank, 1),
        "hr@3": hr_at_k(rank, 3),
        "hr@5": hr_at_k(rank, 5),
        "ndcg@5": ndcg_at_k(rank, 5),
        "mrr": mrr(rank),
        "positive_rank": float(rank),
    }


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def load_items(items_parquet: Path) -> Dict[str, dict]:
    """note_id -> {title, brand, category_l1, category_l2, price, content}."""
    import pandas as pd

    df = pd.read_parquet(items_parquet)
    out = {}
    for rec in df.to_dict(orient="records"):
        pa = rec.get("parsed_attr") or {}
        if isinstance(pa, str):
            try:
                pa = json.loads(pa)
            except Exception:
                pa = {}
        out[rec["note_id"]] = {
            "title": rec.get("title") or "",
            "brand": (pa.get("brand_name") or "").strip(),
            "category_l1": pa.get("category_l1") or "",
            "category_l2": pa.get("category_l2") or "",
            "price": pa.get("price") or "",
            "content": (rec.get("content") or "")[:400],
            "label": rec.get("label") or "",
        }
    return out


def norm_brand(b: str) -> str:
    """Amazon brand_name often carries a ' Format: ...' suffix; strip for grouping."""
    if not b:
        return ""
    b = b.split("Format:")[0]
    return " ".join(b.lower().split())
