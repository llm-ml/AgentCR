"""Aggregate and persist evaluation results."""

from __future__ import annotations

from typing import Any, Dict, List

from ..utils.io import write_json, write_jsonl
from .metrics import aggregate_metrics


def build_report(
    per_sample_by_split: Dict[str, List[Dict[str, Any]]],
    extra: Dict[str, Any] = None,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {"splits": {}}
    for split, rows in per_sample_by_split.items():
        report["splits"][split] = aggregate_metrics(rows)
    if extra:
        report.update(extra)
    return report


def save_report(
    cfg,
    per_sample_by_split: Dict[str, List[Dict[str, Any]]],
    extra: Dict[str, Any] = None,
) -> Dict[str, Any]:
    report = build_report(per_sample_by_split, extra)
    write_json(str(cfg.out("eval", "metrics.json")), report)
    # per-sample
    flat: List[Dict[str, Any]] = []
    for split, rows in per_sample_by_split.items():
        flat.extend(rows)
    write_jsonl(str(cfg.out("eval", "per_sample_metrics.jsonl")), flat)
    return report
