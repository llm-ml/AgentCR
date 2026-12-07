#!/usr/bin/env bash
# Generate the LLM training traces of one setting (needs scripts/prepare_candidates.sh first).
#
# --setting cf_hard: closed-loop MAS rollout over ALL users with the base LLM.
#   Memory -> Evidence -> Rank(prompt) -> Reflection -> MemoryUpdater, chronological per user
#   (train windows update memory/reflection; valid/test are evaluated with the final memory).
#   Output: $CF_DIR/traces/{train,valid,test}_traces.jsonl
#
# --setting real_retrieved: training traces on REAL SASRec recall lists + the test set.
#   1. for every cf_hard train window, SASRec top-10 on its prefix (positive kept/forced in;
#      pos_in_recall marks natural hits)                      [needs the SASRec checkpoint]
#   2. keep hit-only windows (positive naturally in SASRec top-10) -> $RECALL_TRAIN_SAMPLES
#   3. train traces (recall_memory in reflective_mas_rec/paths.py):
#        rollout : memory(+evidence) trace generation with the base LLM
#        none    : deterministic assembly, empty memory, no LLM
#   4. test set = SASRec top-10 recall-hit test users;
#        rollout : memory taken from the cf_hard test trace of the same user
#                  (REQUIRES --setting cf_hard traces first)
#        none    : empty memory (users from the cf_hard test samples)
#   Output: $RECALL_TRAIN_TRACES, $RECALL_INPUT
#
# LLM steps are sharded over $GPUS by disjoint user windows. Collaborative memory
# is local to each worker. Multi-node: SHARD_TOTAL / SHARD_BASE (see lib/common.sh).
#
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/generate_traces.sh --dataset cd --setting cf_hard
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/generate_traces.sh --dataset cd --setting real_retrieved
#   quick check: MAX_USERS=8 GPUS=0 bash scripts/generate_traces.sh --dataset cd --setting cf_hard
source "$(dirname "$0")/lib/common.sh"; parse_args "$@"; require_setting; ds_setup "$DS"

cf_hard_traces() {
  if have "$CF_DIR/traces/test_traces.jsonl"; then LOG "traces exist ($CF_DIR/traces), skip (FORCE=1 to redo)"; return 0; fi
  NU=$(count_users "$CF_DIR/samples")
  [ -n "${MAX_USERS:-}" ] && NU=$(( MAX_USERS < NU ? MAX_USERS : NU ))
  SHARDS=$CF_DIR/shards
  run_sharded_rollout "$CFG_DIR/cfhard_rollout.yaml" "$CF_DIR/samples" "$SHARDS" "$NU" cfhard_rollout
  gpu_list
  merge_shard_traces "$SHARDS" "$CF_DIR/traces" "${SHARD_TOTAL:-${#GPU_ARR[@]}}"
  LOG "CFHARD_TRACES_DONE"
}

real_retrieved_traces() {
  if [ "$RECALL_MEMORY" = rollout ] && ! have "$RECALL_INPUT" && [ ! -s "$CF_DIR/traces/test_traces.jsonl" ]; then
    LOG "ABORT: $DS takes its test memory from the cf_hard test traces;"
    LOG "       run: bash scripts/generate_traces.sh --dataset $DS --setting cf_hard"; exit 1
  fi
  S=$RECALL_DIR/samples; mkdir -p "$S"
  if ! have "$RECALL_TRAIN_TRACES" && ! have "$RECALL_TRAIN_SAMPLES"; then
    if ! have "$S/train_rank_samples_all.jsonl"; then
      rm -f "$S/train_rank_samples_all.jsonl"
      CKPT=$(ls -t "$SASREC_DIR"/SASRec-*.pth | head -1)
      gpu_list
      LOG "1/4 real-recall candidates for train windows (SASRec $CKPT)"
      CUDA_VISIBLE_DEVICES=${GPU_ARR[0]} "$RECBOLE_PY" -m recbole_baselines.scripts.build_recall_train_candidates \
        --checkpoint "$CKPT" --in_samples "$CF_DIR/samples/train_rank_samples.jsonl" \
        --out "$S/train_rank_samples_all.jsonl" --k 10
    fi
    LOG "2/4 hit-only filter"
    rm -f "$RECALL_TRAIN_SAMPLES"
    "$MAS_PY" - "$S/train_rank_samples_all.jsonl" "$RECALL_TRAIN_SAMPLES" <<'PY'
import json, sys
k = 0
with open(sys.argv[1]) as f, open(sys.argv[2], "w") as o:
    for line in f:
        if json.loads(line).get("pos_in_recall") is True:
            o.write(line); k += 1
print(f"wrote {k} recall-hit training samples -> {sys.argv[2]}")
PY
  fi
  if ! have "$RECALL_TRAIN_TRACES"; then
    if [ "$RECALL_MEMORY" = none ]; then
      LOG "3/4 assemble train traces (no memory, no LLM)"
      rm -f "$RECALL_TRAIN_TRACES"
      "$MAS_PY" -m source_conditioned.assemble_recall_traces --samples "$RECALL_TRAIN_SAMPLES" \
        --items "$ITEMS_PARQUET" --out "$RECALL_TRAIN_TRACES"
    else
      # the rollout reads {train,valid,test}_rank_samples.jsonl; only train is generated
      for f in valid test; do [ -e "$S/${f}_rank_samples.jsonl" ] || : > "$S/${f}_rank_samples.jsonl"; done
      NU=$(count_users "$S")
      [ -n "${MAX_USERS:-}" ] && NU=$(( MAX_USERS < NU ? MAX_USERS : NU ))
      LOG "3/4 trace generation over $NU users"
      gpu_list
      run_sharded_rollout "$CFG_DIR/recall_gen.yaml" "$S" "$RECALL_DIR/shards" "$NU" recall_gen
      merge_shard_traces "$RECALL_DIR/shards" "$RECALL_DIR/traces" "${SHARD_TOTAL:-${#GPU_ARR[@]}}" train
    fi
  else LOG "train traces exist ($RECALL_TRAIN_TRACES), skip 1-3"; fi
  if ! have "$RECALL_INPUT"; then
    if [ "$RECALL_MEMORY" = none ]; then MEMSRC=$CF_DIR/samples/test_rank_samples.jsonl   # no memory fields
    else MEMSRC=$CF_DIR/traces/test_traces.jsonl; fi
    LOG "4/4 recall-hit test set (users/memory from $MEMSRC)"
    rm -f "$RECALL_INPUT"
    "$MAS_PY" -m recbole_baselines.scripts.build_recall_intersect --recall "$TOP50" \
      --trace "$MEMSRC" --out_dir "$(dirname "$RECALL_INPUT")" --top_k 10
  fi
  LOG "RECALL_TRACES_DONE"
}

case "$SETTING" in
  cf_hard) cf_hard_traces ;;
  real_retrieved) real_retrieved_traces ;;
esac
