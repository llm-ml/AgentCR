#!/usr/bin/env python
"""Build source-conditioned preserve-correct SFT data.

Reads real-retrieved (line-B) training traces and emits {instruction, input,
output, system, meta} records (the format train_rank_sft.py consumes), using
the SHARED source_prompt.build_source_conditioned_prompt so train==infer.

Deterministic preserve-correct TARGET:
  - source_top1 == positive  -> target ranking = source order          (PRESERVE)
  - source_top1 != positive  -> target = [positive] + rest source order (CORRECT)

No evidence agent. No numeric scores. Source order is context only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import DATASET_KEYS, dataset, load_items, norm_brand
from .source_prompt import (
    INSTRUCTION_SC,
    build_source_conditioned_prompt,
)


def _memory(t, memory_field):
    """Select the exact rank-stage memory; support older non-reflective traces."""
    if memory_field in t:
        return t[memory_field] or {}
    if memory_field == "rank_user_memory":
        return t.get("user_memory_after") or t.get("user_memory_before") or {}
    return {}


def source_order_letters(ric):
    return [c["candidate_id"] for c in sorted(ric, key=lambda c: c["sasrec_rank"])]


def build_target_ranking(ric, positive_cid):
    """Preserve-correct deterministic target."""
    order = source_order_letters(ric)
    src_top1 = order[0]
    if src_top1 == positive_cid:
        return order, "preserve"
    corrected = [positive_cid] + [c for c in order if c != positive_cid]
    return corrected, "correct"


def run(
    ds_key,
    split_limit,
    out_path,
    source_name="SASRec",
    train_traces_override=None,
    memory_field="rank_user_memory",
):
    ds = dataset(ds_key)
    train_traces = (
        Path(train_traces_override) if train_traces_override else ds.train_traces
    )
    if not train_traces or not train_traces.exists():
        raise SystemExit(f"train traces not found: {train_traces}")
    items = load_items(ds.items_parquet)

    n_out = n_skip = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with (
        open(train_traces, encoding="utf-8") as f,
        open(out_path, "w", encoding="utf-8") as w,
    ):
        for line in f:
            line = line.strip()
            if not line:
                continue
            if split_limit and n_out >= split_limit:
                break
            t = json.loads(line)
            ric = t.get("rank_input_candidates") or []
            pos = t.get("positive_candidate_id")
            if len(ric) < 2 or pos is None:
                n_skip += 1
                continue
            if not all(c.get("sasrec_rank") is not None for c in ric):
                n_skip += 1
                continue
            cid_set = {c["candidate_id"] for c in ric}
            if pos not in cid_set:
                n_skip += 1
                continue

            target_ranking, kind = build_target_ranking(ric, pos)
            # history titles/brands/cats for source-conditioned prompt
            hist = t.get("history_items") or []
            hist_titles = [
                items.get(h, {}).get("title", "") for h in hist if h in items
            ]
            hist_brands = {norm_brand(items.get(h, {}).get("brand", "")) for h in hist}
            hist_cats = {items.get(h, {}).get("category_l2", "") for h in hist}

            system, user_prompt = build_source_conditioned_prompt(
                sample_id=t["sample_id"],
                user_memory=_memory(t, memory_field),
                candidates=ric,
                history_titles=hist_titles,
                history_brands=hist_brands,
                history_cats=hist_cats,
                source_name=source_name,
            )

            out_obj = {"sample_id": t["sample_id"], "ranking": target_ranking}
            rec = {
                "instruction": INSTRUCTION_SC,
                "input": user_prompt,
                "output": json.dumps(out_obj, ensure_ascii=False),
                "system": system,
                "meta": {
                    "sample_id": t["sample_id"],
                    "user_id": t.get("user_id"),
                    "split": t.get("split"),
                    "positive_candidate_id": pos,
                    "kind": kind,
                },
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"[build_sft] wrote {n_out} examples -> {out_path} (skipped={n_skip})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cd", choices=DATASET_KEYS)
    ap.add_argument("--limit", type=int, default=0, help="cap output records (0=all)")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--source_name", default="SASRec", help="recall backbone named in the prompt"
    )
    ap.add_argument(
        "--train_traces",
        default=None,
        help="override the training trace path",
    )
    ap.add_argument(
        "--memory_field",
        default="rank_user_memory",
        choices=["rank_user_memory", "user_memory_before", "user_memory_after"],
        help="trace field used as prompt memory",
    )
    args = ap.parse_args()
    run(
        args.dataset,
        args.limit,
        args.out,
        source_name=args.source_name,
        train_traces_override=args.train_traces,
        memory_field=args.memory_field,
    )
