#!/usr/bin/env bash
# Build the rank-agent SFT data of one setting from its training traces, then LoRA SFT
# (lib/lora_sft.sh; the merged model goes to <setting dir>/model/merged_model).
#
# --setting cf_hard: target = positive moved to #1, the rest kept in the rollout rank agent's
#   order; prompt = build_rank_prompt (train == infer).
# --setting real_retrieved: source-conditioned listwise ranker, preserve-correct target.
#   prompt = source_conditioned/source_prompt.py (user state + SASRec source order as rank
#            context + candidate cards + relation context; NO evidence agent, NO scores)
#   target = source top-1 correct -> keep source order (preserve)
#            source top-1 wrong   -> [positive] + rest in source order (correct)
#   output = {"sample_id", "ranking": [full permutation]}
#   env: MEMORY_FIELD=rank_user_memory (default); legacy fields may be selected explicitly
#
#   bash scripts/train.sh --dataset cd --setting cf_hard
#   bash scripts/train.sh --dataset cd --setting real_retrieved
# Multi-node, LoRA recipe and other env knobs: see scripts/lib/lora_sft.sh.
source "$(dirname "$0")/lib/common.sh"; parse_args "$@"; require_setting; ds_setup "$DS"

case "$SETTING" in
  cf_hard)
    SFT=$CF_DIR/sft/rank_agent_sft.jsonl; MODEL_DIR=$CF_DIR/model
    if ! have "$SFT"; then
      rm -f "$SFT"; mkdir -p "$CF_DIR/sft"
      LOG "build cf_hard SFT data <- $CF_DIR/traces/train_traces.jsonl"
      "$MAS_PY" -m reflective_mas_rec.scripts.build_sft_data \
        --trace_path "$CF_DIR/traces/train_traces.jsonl" --output_path "$SFT"
    fi ;;
  real_retrieved)
    SFT=$SC_DIR/sft_data.jsonl; MODEL_DIR=$SC_DIR/model
    if ! have "$SFT"; then
      rm -f "$SFT"
      LOG "build preserve-correct SFT data <- $RECALL_TRAIN_TRACES"
      "$MAS_PY" -m source_conditioned.build_preserve_correct_sft --dataset "$DS" \
        --memory_field "${MEMORY_FIELD:-rank_user_memory}" \
        --out "$SFT"
    fi ;;
esac
LOG "sft examples: $(wc -l < "$SFT")"
bash "$LIB/lora_sft.sh" "$SFT" "$MODEL_DIR"
LOG "TRAIN_DONE ($SETTING) -> $MODEL_DIR/merged_model"
