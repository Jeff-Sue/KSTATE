#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
cmd=${1:-help}
case "$cmd" in
    test-code) exec python -m unittest discover -s KState/GRPO -t . -v ;;
    check|baseline|serve|sample|smoke|train|export|dev|test) ;;
    *) echo "bash KState/GRPO/run.sh {test-code|check|baseline|serve|sample|smoke|train|export|dev|test}"; exit 2 ;;
esac
shift
source KState/GRPO/models.sh
KSC=${KSC:-$SFT_KSC}
PRE=${PRE:-$SFT_PRE}
POST=${POST:-$SFT_POST}
: "${KSC:?Set SFT_KSC in KState/GRPO/models.sh}"
: "${PRE:?Set SFT_PRE in KState/GRPO/models.sh}"
: "${POST:?Set SFT_POST in KState/GRPO/models.sh}"
EP=${EP:-Datasets/OR-ShARC/data/episode}
INIT=${INIT:-artifacts/initialization}
MODE=${MODE:-lora}
OUT=${OUT:-artifacts/GRPO/$MODE}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
IFS=',' read -ra gpu <<< "$GPUS"
if [[ ${#gpu[@]} != 8 || $(printf '%s\n' "${gpu[@]}" | sort -u | wc -l) -ne 8 ]]; then
    echo "GPUS must list eight distinct GPU IDs" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpu[*]:0:6}")
PRE_PORT=${PRE_PORT:-8011}
POST_PORT=${POST_PORT:-8012}
MAX_LENGTH=${MAX_LENGTH:-16384}
MAX_NEW=${MAX_NEW:-4096}
common=(--pre-merged "$PRE" --post-merged "$POST" --user-model "${API_MODEL:-gpt-6.1-sol}"
        --max-turns "${TURNS:-5}" --max-length "$MAX_LENGTH" --max-new-tokens "$MAX_NEW"
        --seed "${SEED:-42}" --config "${API_CONFIG:-Model/config.local.json}")
case "$cmd" in
    serve)
        # Foreground supervisor. Stop only the two children of this command.
        args=(--host 127.0.0.1 --max-model-len "$MAX_LENGTH" --generation-config vllm
              --gpu-memory-utilization 0.70 --dtype bfloat16 --max-num-seqs 32)
        children=()
        stop_services() {
            trap - EXIT INT TERM
            for pid in "${children[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
            wait || true
        }
        trap stop_services EXIT
        trap 'exit 130' INT TERM
        CUDA_VISIBLE_DEVICES=${gpu[6]} vllm serve "$PRE" "${args[@]}" \
            --port "$PRE_PORT" --served-model-name pre_policy &
        children+=("$!")
        CUDA_VISIBLE_DEVICES=${gpu[7]} vllm serve "$POST" "${args[@]}" \
            --port "$POST_PORT" --served-model-name post_policy &
        children+=("$!")
        wait -n
        exit 1 ;;
    check|sample|smoke|train)
        run="$cmd"
        training=("${common[@]}" --ksc "$KSC" --episodes "$EP/train.json"
                  --initialization "$INIT/train_top5.json" --mode "$MODE" --gpus 6
                  --pre-url "http://127.0.0.1:$PRE_PORT/v1" --post-url "http://127.0.0.1:$POST_PORT/v1"
                  --split-seed "${SPLIT_SEED:-42}" --group-size "${GROUP:-4}"
                  --tasks-per-batch "${TASKS:-4}" --concurrency "${CONCURRENCY:-16}"
                  --epochs "${EPOCHS:-1}" --gpu-memory "${GPU_MEMORY:-0.45}")
        if [[ ${ALL_TRAIN:-0} == 1 ]]; then training+=(--all-train); fi
        if [[ -n ${LR:-} ]]; then training+=(--lr "$LR"); fi
        if [[ $cmd == check ]]; then run=train; training+=(--dry-run); fi
        if [[ $cmd == sample ]]; then training+=(--sample-only --max-steps 4); fi
        if [[ $cmd == smoke ]]; then training+=(--max-steps 2); fi
        exec python -m KState.GRPO.train "${training[@]}" --output-dir "$OUT/$run" "$@" ;;
    export|baseline|dev|test)
        model="$KSC"
        split=dev
        eval_dir="$OUT/baseline"
        if [[ $cmd != baseline ]]; then
            step=$(python - "$OUT/train" "${STEP:-}" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
state = json.loads((folder / 'progress.json').read_bytes())
s = int(sys.argv[2] or state['step'])
if not 0 < s <= state['step'] or not (folder / f'global_step_{s}/actor/kstate_export.json').is_file():
    raise SystemExit(f'No complete checkpoint at {s}')
if not json.loads((folder / f'metrics/{s:06d}.json').read_bytes())['updates']:
    raise SystemExit('No active groups updated this model. Check train/metrics/.')
print(s)
PY
)
            model="$OUT/export/ksc-$step"
            CUDA_VISIBLE_DEVICES="" python -m KState.GRPO.export \
                --checkpoint "$OUT/train/global_step_$step/actor" --ksc "$KSC" \
                --mode "$MODE" --output-dir "$model"
            if [[ $cmd == export ]]; then exit 0; fi
            eval_dir="$OUT/${cmd}_$step"
            if [[ $cmd == test ]]; then split=test; fi
        fi
        python -m torch.distributed.run --standalone --nproc-per-node=6 --module KState.GRPO.evaluate \
            "${common[@]}" --ksc "$model" --episodes "$EP/$split.json" \
            --initialization "$INIT/${split}_top5.json" --output-dir "$eval_dir" "$@"
        python KWorld/Evaluation/analyze.py --runs "$eval_dir" --output-dir "$eval_dir/report" --no-plots
        cat "$eval_dir/report/main_results.csv" ;;
esac
