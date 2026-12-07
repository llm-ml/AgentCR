#!/usr/bin/env bash
# Run the whole pipeline for one dataset, in order:
#   prepare_candidates -> generate_traces -> train -> evaluate (trained model, zero-shot base
#   model and, for cf_hard, SASRec)
# for the chosen setting(s). Every step skips outputs that already exist, so the script can be
# re-run after an interruption.
#
#   --dataset <key>     dataset key (python -m reflective_mas_rec.scripts.prepare_config --list)
#   --setting <name>    cf_hard | real_retrieved | all (default: all)
#
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/run_pipeline.sh --dataset cd
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/run_pipeline.sh --dataset cd --setting real_retrieved
# real_retrieved on datasets with recall_memory=rollout also generates the cf_hard traces,
# because its test-user memory comes from them.
source "$(dirname "$0")/lib/common.sh"
ARGS=("$@"); SET=all
for ((k = 0; k < ${#ARGS[@]}; k++)); do
  if [ "${ARGS[$k]}" = --setting ]; then SET=${ARGS[$((k + 1))]:-}; unset 'ARGS[k]' 'ARGS[k+1]'; fi
done
parse_args "${ARGS[@]}"
case "$SET" in
  all) SETTINGS=(cf_hard real_retrieved) ;;
  cf_hard|real_retrieved) SETTINGS=("$SET") ;;
  *) echo "unknown --setting $SET (cf_hard | real_retrieved | all)" >&2; exit 2 ;;
esac
ds_setup "$DS"
GPU0=${GPUS:-0}; GPU0=${GPU0%%,*}
run() { LOG ">>> $*"; bash "$SCRIPTS/$1" "${@:2}"; }

GPU=$GPU0 run prepare_candidates.sh --dataset "$DS"
if [ "${SETTINGS[*]}" = real_retrieved ] && [ "$RECALL_MEMORY" = rollout ]; then
  run generate_traces.sh --dataset "$DS" --setting cf_hard
fi
for S in "${SETTINGS[@]}"; do
  run generate_traces.sh --dataset "$DS" --setting "$S"
  run train.sh --dataset "$DS" --setting "$S"
  if [ "$S" = cf_hard ]; then
    run evaluate.sh --dataset "$DS" --setting cf_hard
    run evaluate.sh --dataset "$DS" --setting cf_hard --model base
    GPU=$GPU0 run evaluate.sh --dataset "$DS" --setting cf_hard --model sasrec
  else
    GPU=$GPU0 run evaluate.sh --dataset "$DS" --setting real_retrieved
    GPU=$GPU0 run evaluate.sh --dataset "$DS" --setting real_retrieved --model base
  fi
done
LOG "PIPELINE_DONE ($DS: ${SETTINGS[*]})"
