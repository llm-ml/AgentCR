#!/usr/bin/env bash
# Evaluate a ranker on the test set of one setting (greedy decoding, thinking off).
#
#   --model <dir>   a trained model (default: the model trained by scripts/train.sh)
#   --model base    the base LLM ($BASE_MODEL) as a zero-shot prompt ranker
#   --model sasrec  the SASRec baseline (cf_hard; for real_retrieved the SASRec source order
#                   is already reported next to every model in <tag>.json)
#   --tag <name>    output name (default: sft / zeroshot / sasrec)
#
# --setting cf_hard: the rank agent on the cf_hard TEST traces (memory + evidence from the
#   rollout), one shard per GPU, aggregated into $CF_DIR/eval/<tag>/metrics.json. A parse
#   failure counts as a miss.
# --setting real_retrieved: the source-conditioned ranker on the recall-hit test users
#   (10 SASRec candidates; a parse failure falls back to the source order). Writes
#   $SC_DIR/eval/<tag>.{json,per_sample.jsonl,full.jsonl}. Datasets with recall_memory=none
#   have an empty user memory, exactly as in training.
#
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/evaluate.sh --dataset cd --setting cf_hard
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/evaluate.sh --dataset cd --setting cf_hard --model base
#   GPU=0 bash scripts/evaluate.sh --dataset cd --setting cf_hard --model sasrec
#   GPU=0 bash scripts/evaluate.sh --dataset cd --setting real_retrieved
#   GPU=0 bash scripts/evaluate.sh --dataset cd --setting real_retrieved --model base
source "$(dirname "$0")/lib/common.sh"; parse_args "$@"; require_setting; ds_setup "$DS"

case "$MODEL" in
  "")     TAG=${TAG:-sft} ;;
  base)   MODEL=$BASE_MODEL; TAG=${TAG:-zeroshot} ;;
  sasrec) TAG=${TAG:-sasrec} ;;
  *)      TAG=${TAG:-sft} ;;
esac

cf_hard_sasrec() {   # SASRec on the exact cf_hard test candidate sets (needs prepare_candidates)
  EV=$CF_DIR/eval/sasrec; mkdir -p "$EV"
  if have "$EV/metrics.per_sample.jsonl"; then LOG "exists: $EV/metrics.per_sample.jsonl (FORCE=1 to redo)"
  else
    unlink_if_link "$EV/metrics.json" "$EV/metrics.per_sample.jsonl"
    CUDA_VISIBLE_DEVICES=${GPU:-0} "$RECBOLE_PY" -m recbole_baselines.scripts.eval_sasrec_on_cfhard \
      --checkpoint "$SASREC_DIR/SASRec-*.pth" --splits "$RECBOLE_SPLITS" \
      --traces "$CF_DIR/samples/test_rank_samples.jsonl" --out "$EV/metrics.json"
  fi
  LOG "EVAL_DONE (cf_hard, sasrec) -> $EV/metrics.json"
}

cf_hard_llm() {
MODEL=${MODEL:-$CF_DIR/model/merged_model}
EV=$CF_DIR/eval/$TAG; mkdir -p "$EV"
gpu_list; K=${#GPU_ARR[@]}
"$MAS_PY" - "$CF_DIR/traces/test_traces.jsonl" "$EV" "$K" "${LIMIT:-0}" <<'PY'
import math, sys
trace, outd, k, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
lines = open(trace).readlines()
if limit: lines = lines[:limit]
sz = math.ceil(len(lines) / k)
for i in range(k):
    open(f"{outd}/test_s{i}.jsonl", "w").writelines(lines[i * sz:(i + 1) * sz])
print(f"split {len(lines)} test traces -> {k} shards")
PY
mas_env
pids=()
for i in "${!GPU_ARR[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPU_ARR[$i]} VLLM_PORT=$((${PORT_BASE:-20000} + 5000 + i * 113)) \
    "$MAS_PY" -m reflective_mas_rec.scripts.eval_trained_rank --model "$MODEL" \
      --trace "$EV/test_s$i.jsonl" --out "$EV/eval_s$i.json" --tp 1 --max-model-len 12288 \
      > "$EV/eval_s$i.log" 2>&1 &
  pids+=($!); sleep "${STAGGER:-10}"
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
[ "$fail" -eq 0 ] || { LOG "ABORT: $fail eval shard(s) failed, see $EV/eval_s*.log"; exit 1; }
"$MAS_PY" - "$EV" <<'PY'
import glob, json, math, sys
d = sys.argv[1]
ranks = []
for f in sorted(glob.glob(f"{d}/eval_s*.per_sample.jsonl")):
    ranks += [json.loads(l)["positive_rank"] for l in open(f)]
pf = sum(json.load(open(f)).get("parse_fail", 0) for f in glob.glob(f"{d}/eval_s*.json"))
n = len(ranks)
m = {"n": n, "parse_fail": pf}
for k in (1, 3, 5):
    m[f"R@{k}"] = sum(r <= k for r in ranks) / n
    m[f"NDCG@{k}"] = sum(1 / math.log2(r + 1) for r in ranks if r <= k) / n
m["MRR"] = sum(1 / r for r in ranks) / n
json.dump(m, open(f"{d}/metrics.json", "w"), indent=2)
PY
LOG "EVAL_DONE (cf_hard, $TAG) -> $EV/metrics.json"
}

real_retrieved_llm() {
  MODEL=${MODEL:-$SC_DIR/model/merged_model}
  PRED=${PRED:-$SC_DIR/eval/$TAG}; mkdir -p "$(dirname "$PRED")"
  mas_env
  export CUDA_VISIBLE_DEVICES=${GPU:-0} VLLM_PORT=${VLLM_PORT:-$((22000 + ${GPU:-0} * 97))}
  "$MAS_PY" -m source_conditioned.evaluate_ranker --dataset "$DS" --config "$CFG_DIR/recall_eval.yaml" \
    --model "$MODEL" --out "$PRED" ${LIMIT:+--limit $LIMIT} ${EVAL_EXTRA:-}
  LOG "EVAL_DONE (real_retrieved, $TAG) -> $PRED.{json,per_sample.jsonl,full.jsonl}"
}

case "$SETTING:$MODEL" in
  cf_hard:sasrec) cf_hard_sasrec ;;
  cf_hard:*) cf_hard_llm ;;
  real_retrieved:sasrec)
    echo "real_retrieved reports the SASRec source order in every <tag>.json (key SASRec_baseline);" >&2
    echo "evaluate a model instead (default, or --model base)." >&2; exit 2 ;;
  real_retrieved:*) real_retrieved_llm ;;
esac
