#!/usr/bin/env python
"""Assemble line-B (real_retrieved) train traces WITHOUT an LLM, for datasets registered with
recall_memory="none" (Grocery).

The preserve-correct SFT builder (build_preserve_correct_sft.py) reads only these trace fields:
sample_id, user_id, history_items, positive_candidate_id, user_memory_before and
rank_input_candidates[{candidate_id, note_id, item_compact_info, sasrec_rank}]. Without user
memory, all of them are deterministic functions of the hit-only train samples (scripts/generate_traces.sh, step 2)
and items.parquet, so the memory(+evidence) rollout is unnecessary.

Conventions (identical to the rollout traces):
  * letters A..J follow the sample's candidate_items order (already shuffled at sample build);
  * sasrec_rank = the sample's sasrec_rank_map (1 = SASRec top-1);
  * item cards = reflective_mas_rec.data.item_card.build_item_compact_card(max_content_chars=160);
  * user_memory_before = {}.

  python -m source_conditioned.assemble_recall_traces --samples <hit-only train_rank_samples.jsonl> \
      --items <items.parquet> --out <train_traces.jsonl>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from reflective_mas_rec.data.dataset import load_items
from reflective_mas_rec.data.item_card import build_item_compact_card


def letters(n):
    return [chr(ord("A") + i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="hit-only line-B train samples")
    ap.add_argument("--items", required=True, help="items.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_content_chars", type=int, default=160)
    args = ap.parse_args()

    items = load_items(args.items)
    n_in = n_out = n_skip = 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{args.out}.tmp{os.getpid()}"
    with (
        open(args.samples, encoding="utf-8") as f,
        open(tmp, "w", encoding="utf-8") as w,
    ):
        for line in f:
            if not line.strip():
                continue
            n_in += 1
            s = json.loads(line)
            if (
                s.get("pos_in_recall") is False
            ):  # defensive: the input should be hit-only
                n_skip += 1
                continue
            cands = s["candidate_items"]
            rank = s["sasrec_rank_map"]
            cid_map = dict(zip(letters(len(cands)), cands))
            note_to_cid = {n: c for c, n in cid_map.items()}
            rec = {
                "sample_id": s["sample_id"],
                "user_id": s["user_id"],
                "split": s.get("split", "train"),
                "history_items": s["history_items"],
                "positive_item": s["positive_item"],
                "candidate_items": cands,
                "candidate_id_map": cid_map,
                "positive_candidate_id": note_to_cid[s["positive_item"]],
                "rank_user_memory": {},
                "user_memory_before": {},
                "rank_input_candidates": [
                    {
                        "candidate_id": note_to_cid[n],
                        "note_id": n,
                        "item_compact_info": build_item_compact_card(
                            items.get(n), args.max_content_chars
                        ),
                        "sasrec_rank": rank[n],
                    }
                    for n in cands
                ],
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
    os.replace(tmp, args.out)
    print(
        f"[assemble_recall_traces] in={n_in} out={n_out} skipped={n_skip} -> {args.out}"
    )


if __name__ == "__main__":
    main()
