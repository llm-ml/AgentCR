"""Evaluate SASRec on the EXACT same cf_hard 10-way candidate sets that the MAS
prompt pipeline ranked, so the two are directly comparable (same users, same
history, same 1-positive + 9-hard-negative candidate list, same metric fn).

For each MAS test trace:
  - reconstruct the user's history sequence from the splits file (train + valid),
    identical to how export_cf_hard_negatives.py fed SASRec (no test leakage),
  - run SASRec full_sort_predict -> scores over all catalog items,
  - restrict to the trace's 10 candidate item tokens, rank by score desc,
  - compute HR@1/HR@5/NDCG@5/MRR via the MAS metric fn.

Aggregate == SASRec's R@k on cf_hard, apples-to-apples with the MAS rank agent.
Per-sample rows carry sample_id/user_id so they can be paired with LLM evals.

Usage (recbole env; driver: scripts/evaluate.sh --setting cf_hard --model sasrec):
  python -m recbole_baselines.scripts.eval_sasrec_on_cfhard \
    --checkpoint "outputs/cd/sasrec/ckpt/SASRec-*.pth" \
    --splits recbole_baselines/dataset/cds_splits.jsonl \
    --traces outputs/cd/cfhard/samples/test_rank_samples.jsonl \
    --out outputs/cd/cfhard/eval/sasrec/metrics.json
(--traces accepts the cf_hard test traces or the test samples: same candidates/positive.)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List

import numpy as np
import torch
from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.interaction import Interaction
from recbole.utils import get_model, init_seed


def load_model_and_dataset(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config: Config = ckpt["config"]
    config["device"] = device
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    model = get_model(config["model"])(config, dataset).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.load_other_parameter(ckpt.get("other_parameter"))
    model.eval()
    return model, dataset, config


def positive_rank(ranking: List[str], pos: str) -> int:
    try:
        return ranking.index(pos) + 1
    except ValueError:
        return len(ranking) + 1


K_VALUES = [1, 3, 5, 10]


def sample_metrics(ranking: List[str], pos: str, nc: int) -> Dict[str, float]:
    r = positive_rank(ranking, pos)
    m: Dict[str, float] = {
        "positive_rank": r,
        "num_candidates": nc,
        "mrr": 1.0 / r if r > 0 else 0.0,
    }
    for k in K_VALUES:
        m[f"recall@{k}"] = 1.0 if r <= k else 0.0
        m[f"ndcg@{k}"] = (1.0 / math.log2(r + 1)) if r <= k else 0.0
    # backward-compat aliases
    m["hr@1"] = m["recall@1"]
    m["hr@5"] = m["recall@5"]
    return m


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=512)
    args = ap.parse_args()

    matches = sorted(glob.glob(args.checkpoint))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matched: {args.checkpoint}")
    checkpoint_path = matches[-1]
    device = args.device if torch.cuda.is_available() else "cpu"
    model, dataset, config = load_model_and_dataset(checkpoint_path, device)

    iid_field = config["ITEM_ID_FIELD"]
    item_seq_field = getattr(model, "ITEM_SEQ")
    item_seq_len_field = getattr(model, "ITEM_SEQ_LEN")
    max_len = int(config["MAX_ITEM_LIST_LENGTH"])
    id2tok = dataset.field2id_token[iid_field]
    tok2id = {t: i for i, t in enumerate(id2tok)}

    # splits: user_id -> (train_items, valid_item)  [history == what SASRec saw]
    hist_by_user: Dict[str, List[str]] = {}
    with open(args.splits, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u = json.loads(line)
            hist_by_user[u["user_id"]] = list(u["train_items"]) + [u["valid_item"]]

    # load traces (each carries the 10-way candidate set + positive)
    traces = []
    with open(args.traces, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))

    per_sample: List[Dict[str, float]] = []
    skipped = 0
    buf_seqs, buf_lens, buf_meta = [], [], []

    def flush():
        if not buf_seqs:
            return
        item_seq = torch.tensor(buf_seqs, dtype=torch.long, device=device)
        item_len = torch.tensor(buf_lens, dtype=torch.long, device=device)
        inter = Interaction({item_seq_field: item_seq, item_seq_len_field: item_len})
        scores = model.full_sort_predict(inter.to(device))
        scores = scores.view(len(buf_seqs), -1).detach().cpu().numpy()
        for row, meta in enumerate(buf_meta):
            s = scores[row]
            # rank the trace's 10 candidate note_ids by SASRec score desc.
            # candidates not in the SASRec vocab get -inf (ranked last).
            cand_note_ids = meta["cand_note_ids"]
            cand_scores = []
            for nid in cand_note_ids:
                iid = tok2id.get(nid)
                cand_scores.append(s[iid] if iid is not None else -1e30)
            order = np.argsort(-np.array(cand_scores))
            ranking = [cand_note_ids[i] for i in order]
            m = sample_metrics(ranking, meta["pos_note_id"], len(cand_note_ids))
            m = {"sample_id": meta["sample_id"], "user_id": meta["user_id"], **m}
            per_sample.append(m)
        buf_seqs.clear()
        buf_lens.clear()
        buf_meta.clear()

    for t in traces:
        uid = t["user_id"]
        cmap = t.get("candidate_id_map") or {}
        # positive note_id: map letter -> note_id (fall back to positive_item);
        # samples (no letter map) carry candidate_items directly
        pos_letter = t.get("positive_candidate_id")
        pos_note_id = cmap.get(pos_letter) or t.get("positive_item")
        cand_note_ids = list(cmap.values()) or list(t.get("candidate_items") or [])
        hist_toks = hist_by_user.get(uid)
        if not cand_note_ids or pos_note_id is None or hist_toks is None:
            skipped += 1
            continue
        hist_ids = [tok2id[x] for x in hist_toks if x in tok2id][-max_len:]
        seq_len = len(hist_ids)
        padded = hist_ids + [0] * (max_len - seq_len)
        buf_seqs.append(padded)
        buf_lens.append(max(seq_len, 1))
        buf_meta.append(
            {
                "user_id": uid,
                "sample_id": t.get("sample_id"),
                "cand_note_ids": cand_note_ids,
                "pos_note_id": pos_note_id,
            }
        )
        if len(buf_seqs) >= args.batch_size:
            flush()
    flush()

    n = len(per_sample)
    keys = (
        [f"recall@{k}" for k in K_VALUES]
        + [f"ndcg@{k}" for k in K_VALUES]
        + ["mrr", "positive_rank", "hr@1", "hr@5"]
    )
    agg = {"count": n, "skipped": skipped, "num_candidates": 10}
    for k in keys:
        agg[k] = sum(m[k] for m in per_sample) / n if n else 0.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    # per-sample dump (positive_rank per user) so metrics are offline-recomputable
    ps_path = os.path.splitext(args.out)[0] + ".per_sample.jsonl"
    with open(ps_path, "w", encoding="utf-8") as f:
        for m in per_sample:
            f.write(json.dumps(m) + "\n")
    print(f"wrote -> {args.out}")
    print(f"per-sample -> {ps_path}")


if __name__ == "__main__":
    main()
