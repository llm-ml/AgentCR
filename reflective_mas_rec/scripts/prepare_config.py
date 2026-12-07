"""CLI: list datasets, export pipeline paths and render runtime configurations.

Run from the repository root:
  python -m reflective_mas_rec.scripts.prepare_config --list
  python -m reflective_mas_rec.scripts.prepare_config cd --make-configs --shell
"""

import argparse
import os
import shlex
import sys

from reflective_mas_rec.paths import DATASETS, get_dataset_paths, render_configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="?", choices=list(DATASETS))
    ap.add_argument("--shell", action="store_true")
    ap.add_argument("--make-configs", action="store_true")
    ap.add_argument(
        "--base-model", default=os.environ.get("BASE_MODEL", "./models/Qwen/Qwen3-8B")
    )
    ap.add_argument("--provider", default=os.environ.get("LLM_PROVIDER", "vllm"))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.ds:
        for k, (d, rb, mem) in DATASETS.items():
            print(f"{k:<26} {d}  (recbole: {rb}, recall memory: {mem})")
        return
    if args.make_configs:
        for f in render_configs(args.ds, args.base_model, args.provider):
            print(f"[make_configs] {f}", file=sys.stderr)
    if args.shell:
        for k, v in get_dataset_paths(args.ds).items():
            print(f"export {k}={shlex.quote(v)}")


if __name__ == "__main__":
    main()
