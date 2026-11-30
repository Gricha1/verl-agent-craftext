#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?}" "${RUN_ROOT:?}" "${D_TOK:?}" "${D_DYN:?}" "${D_HEADS:?}" "${D_CRITIC:?}"
phase3="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
phase4="$phase3/../phase4_world_model"
export PYTHONPATH="$phase3:$phase3/craftext_integration/vllm_plugin_site:${PYTHONPATH:-}"
export D_CRAFTER_TEXT=true PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export VLLM_WORKER_MULTIPROC_METHOD=spawn

case "${1:-smoke}" in
    smoke)
        planner=(--envs 4 --rollout-steps 12 --train-every 4 --minibatch 8 --updates 2
                 --val-envs 2 --val-cap 6 --validate-every 2 --save-every 2 --vllm-memory 0.20)
        world=(--world-ft-steps 2 --world-batch 4 --world-buffer 32)
        ;;
    benchmark)
        planner=(--updates 3 --validate-every 20 --save-every 3)
        world=(--world-ft-steps 8 --world-batch 16 --world-buffer 2048)
        ;;
    train)
        planner=()
        world=(--world-ft-steps 8 --world-batch 16 --world-buffer 2048)
        ;;
    *) exit 2 ;;
esac

if [[ "${SF_PHASIC_BC:-0}" == 1 ]]; then
    : "${SF_TEACHER_TRAIN:?}" "${SF_TEACHER_LABELS:?}" "${SF_TEACHER_LATENTS:?}"
    planner+=(--phasic-every 2 --teacher-train-dir "$SF_TEACHER_TRAIN"
              --teacher-label-file "$SF_TEACHER_LABELS" --teacher-latent-file "$SF_TEACHER_LATENTS")
    if [[ "${1:-smoke}" == smoke ]]; then planner+=(--phasic-steps 2 --phasic-batch 8); fi
    world+=(--require-hl)
fi

[[ ! -e "$RUN_ROOT/settings.json" ]]
mkdir -p "$RUN_ROOT/dreamer"
socket=/tmp/crafter_sf_dreamer.sock
PYTHONPATH="${DREAMER_PYTHONPATH:-}:$PYTHONPATH" python3 "$phase4/dreamer_service.py" \
    --tok "$D_TOK" --dyn "$D_DYN" --heads "$D_HEADS" --critic "$D_CRITIC" \
    --horizon 8 --K 1 --dream-samples 1 --pessimism 0 --critic-pessimism 0 \
    --critic-ft-steps 0 --critic-lr 1e-5 --critic-anchor 0.25 --world-lr 1e-5 \
    "${world[@]}" --socket "$socket" --out "$RUN_ROOT/dreamer" > "$RUN_ROOT/dreamer/service.log" 2>&1 &
dreamer_pid=$!
trap 'kill "$dreamer_pid" 2>/dev/null || true' EXIT
for ((attempt = 0; attempt < 120; attempt++)); do
    kill -0 "$dreamer_pid" || { tail -n 50 "$RUN_ROOT/dreamer/service.log" >&2; exit 1; }
    [[ ! -S "$socket" ]] || break
    sleep 1
done
[[ -S "$socket" ]] || { echo 'Dreamer did not open the socket' >&2; exit 1; }

python3 -m craftext_integration.sf_crafter_grpo --model "$MODEL_PATH" --output "$RUN_ROOT" \
    --dreamer-socket "$socket" "${planner[@]}"
