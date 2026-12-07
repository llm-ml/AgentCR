"""Dataset registry + output layout for the whole pipeline (single source of truth).

Every driver script and every python entry point resolves dataset paths through
this module, so a dataset only has to be registered once (DATASETS below).

Layout (all relative to the repo root):

  data/<...>/{users,items,interactions}.parquet        DATA_DIR (pipeline schema)
  recbole_baselines/dataset/<recbole_name>/             RecBole atomic files (+ _splits.jsonl)
  outputs/<ds>/
    configs/{cfhard_rollout,recall_gen,recall_eval}.yaml   rendered from configs/templates
    sasrec/ckpt/SASRec-*.pth                               main SASRec (candidate source)
    sasrec/top50_recall.jsonl                              real recall list (line B)
    sasrec/cf_hard_negatives.jsonl                         top-200 hard negatives (line A)
    cfhard/samples|shards|traces|sft|model|eval            line A: MAS rollout -> SFT -> eval
    recall/samples|shards|traces|eval_input                line B: recall traces + hit-user eval set
    sc/sft_data.jsonl, sc/model, sc/eval                   source-conditioned preserve-correct SFT


AGENTR_OUT_ROOT (env, default "outputs") relocates the whole outputs/ tree, e.g. for a smoke run.

CLI:
  python -m reflective_mas_rec.scripts.prepare_config <ds> --shell          # `eval "$(...)"` -> exports DS, DATA_DIR, ...
  python -m reflective_mas_rec.scripts.prepare_config <ds> --make-configs   # render outputs/<ds>/configs/*.yaml
  python -m reflective_mas_rec.scripts.prepare_config --list
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# key -> (data dir relative to REPO_ROOT, RecBole dataset name, real_retrieved user-memory mode)
# recbole_name is baked into SASRec checkpoints (they reload their dataset by name),
# which is why CD keeps its historical name "cds".
# recall_memory:
#   "rollout"  line-B train traces carry LLM user memory (memory+evidence rollout, scripts/generate_traces.sh)
#              and the test memory comes from the cf_hard test trace of the same user.
#   "none"     no user memory: train traces are assembled deterministically (no LLM) with an
#              empty memory; test inputs have an empty memory too (Grocery).
DATASETS = {
    "cd": ("data/amazon/CDs_and_Vinyl", "cds", "rollout"),
    "kindle_store": ("data/amazon/Kindle_Store", "kindle_store", "rollout"),
    "grocery_and_gourmet_food": (
        "data/amazon/Grocery_and_Gourmet_Food",
        "grocery_and_gourmet_food",
        "none",
    ),
}


def get_dataset_paths(ds: str) -> dict[str, str]:
    """Return shared pipeline paths and dataset settings for shell and Python callers."""
    if ds not in DATASETS:
        raise KeyError(f"unknown dataset {ds!r}; known: {list(DATASETS)}")
    data_dir, rb, mem = DATASETS[ds]
    out = f"{os.environ.get('AGENTR_OUT_ROOT', 'outputs')}/{ds}"
    return {
        "DS": ds,
        "DATA_DIR": data_dir,
        "ITEMS_PARQUET": f"{data_dir}/items.parquet",
        "RECBOLE_NAME": rb,
        "RECALL_MEMORY": mem,
        "RECBOLE_SPLITS": f"recbole_baselines/dataset/{rb}_splits.jsonl",
        "OUT": out,
        "CFG_DIR": f"{out}/configs",
        "SASREC_DIR": f"{out}/sasrec/ckpt",
        "TOP50": f"{out}/sasrec/top50_recall.jsonl",
        "CF_NEG": f"{out}/sasrec/cf_hard_negatives.jsonl",
        "CF_DIR": f"{out}/cfhard",
        "RECALL_DIR": f"{out}/recall",
        "RECALL_TRAIN_SAMPLES": f"{out}/recall/samples/train_rank_samples.jsonl",
        "RECALL_TRAIN_TRACES": f"{out}/recall/traces/train_traces.jsonl",
        "RECALL_INPUT": f"{out}/recall/eval_input/recall_eval_input.jsonl",
        "SC_DIR": f"{out}/sc",
    }


def resolve_dataset_path(ds: str, key: str) -> Path:
    """Resolve a registered path relative to the repository root."""
    return REPO_ROOT / get_dataset_paths(ds)[key]


def render_configs(ds: str, base_model: str, provider: str = "vllm") -> list[str]:
    """Render the dataset's YAML templates and return their absolute filenames."""
    p = get_dataset_paths(ds)
    subst = dict(p, BASE_MODEL=base_model, PROVIDER=provider)
    out_dir = REPO_ROOT / p["CFG_DIR"]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for tmpl in sorted((REPO_ROOT / "configs/templates").glob("*.yaml")):
        text = tmpl.read_text(encoding="utf-8")
        for k, v in subst.items():
            text = text.replace("{{" + k + "}}", v)
        if "{{" in text:
            raise ValueError(f"unfilled placeholder in {tmpl}")
        dst = out_dir / tmpl.name
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)  # atomic: concurrent drivers may render the same configs
        written.append(str(dst))
    return written
