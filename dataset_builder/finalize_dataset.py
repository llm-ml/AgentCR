"""Assemble the final users file, matching pipeline schema.

Merges personas.jsonl into pipeline-schema users (user_id, profile_fields, llm_output),
writes users.{jsonl,parquet}.

Every user in interactions must appear in users; users without a generated
persona get an empty llm_output.

Usage:
  python -m dataset_builder.finalize_dataset --out-dir data/amazon/Software
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .amazon_common import empty_profile_fields, iter_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)

    # users present in interactions (the ground truth user set)
    inter = pd.read_parquet(out / "interactions.parquet")
    user_ids = sorted(inter["user_id"].unique().tolist())

    personas: Dict[str, str] = {}
    ppath = out / "personas.jsonl"
    if ppath.exists():
        for row in iter_jsonl(str(ppath)):
            personas[row["user_id"]] = row.get("llm_output", "")
    n_missing = sum(1 for u in user_ids if not personas.get(u))
    print(
        f"[finalize] users={len(user_ids):,} personas={len(personas):,} "
        f"missing_persona={n_missing:,}"
    )

    user_rows: List[Dict[str, Any]] = [
        {
            "user_id": uid,
            "profile_fields": empty_profile_fields(),
            "llm_output": personas.get(uid, ""),
        }
        for uid in user_ids
    ]
    with open(out / "users.jsonl", "w", encoding="utf-8") as f:
        for row in user_rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    pd.DataFrame(user_rows).to_parquet(out / "users.parquet", index=False)
    print(f"[finalize] wrote users.{{jsonl,parquet}} ({len(user_rows):,} rows)")

    print(f"[finalize] DONE. dataset root: {out}")


if __name__ == "__main__":
    main()
