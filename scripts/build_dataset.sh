#!/usr/bin/env bash
# Build one Amazon-Reviews-2023 category into the pipeline schema
#   data/amazon/<Category>/{users,items,interactions}.parquet
# (download -> 10-core filter + chronological split + optional downsample to TARGET_USERS
#  -> LLM persona per user -> finalize). The shipped datasets are already built.
#
#   bash scripts/build_dataset.sh --category CDs_and_Vinyl
#   env: TARGET_USERS (15000), TP (1), PERSONA_MODEL ($BASE_MODEL), RAW_DIR (data/amazon_raw)
# Then register the dataset key in reflective_mas_rec/paths.py (DATASETS) if it is not there yet.
source "$(dirname "$0")/lib/common.sh"
CAT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --category) CAT=${2:?--category needs a value}; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done
[ -n "$CAT" ] || { echo "--category is required, e.g. CDs_and_Vinyl" >&2; exit 2; }
RAW_DIR=${RAW_DIR:-data/amazon_raw}
OUT_DIR=data/amazon/$CAT
mas_env
LOG "1/4 download $CAT"
"$MAS_PY" -m dataset_builder.download_raw --category "$CAT" --raw-dir "$RAW_DIR"
LOG "2/4 build (filter + split + prune)"
"$MAS_PY" -m dataset_builder.build_items_interactions --category "$CAT" --raw-dir "$RAW_DIR" --out-dir "$OUT_DIR" \
  --target-users "${TARGET_USERS:-15000}"
LOG "3/4 personas (vLLM, ${PERSONA_MODEL:-$BASE_MODEL})"
"$MAS_PY" -m dataset_builder.generate_personas --profiling "$OUT_DIR/profiling.jsonl" --out "$OUT_DIR/personas.jsonl" \
  --persona-model "${PERSONA_MODEL:-$BASE_MODEL}" --tp "${TP:-1}"
LOG "4/4 finalize"
"$MAS_PY" -m dataset_builder.finalize_dataset --out-dir "$OUT_DIR"
LOG "done -> $OUT_DIR"
