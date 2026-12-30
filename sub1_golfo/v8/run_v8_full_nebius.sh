#!/usr/bin/env bash
set -euo pipefail

PRESET="${1:?Especifica el preset ganador (p. ej. V8_B_d448_1250m)}"
TAG="${2:-${PRESET}}"
shift 2 || shift 1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

WORK="${WORK:-${HOME}/sub1_work}"
PG_DIR="${PG_DIR:-${HOME}/parametro-golfo}"
OUT_ROOT="${WORK}/v8_full"
RUN_DIR="${OUT_ROOT}/${TAG}"
EVAL_ROOT="${OUT_ROOT}/evals/${TAG}"
mkdir -p "${RUN_DIR}" "${EVAL_ROOT}"

# shellcheck disable=SC1091
source "${WORK}/.venv/bin/activate"
TOK="${PG_DIR}/tokenizer/spanislm-16k-baseline/tokenizer.json"

echo "=== [FASE 2 V8] Entrenando run completo <= 2.975e17 FLOPs: ${PRESET} (${TAG}) ==="
python "${WORK}/sub1_golfo/v8/train_v8.py" \
    --preset "${PRESET}" \
    --budget-frac 1.0 \
    --tokenizer "${TOK}" \
    --cache-dir "${WORK}/shard_cache" \
    --salida "${RUN_DIR}" \
    --save-raw-ck100 \
    "$@"

echo "=== [FASE 2 V8] Evaluando los 5 checkpoints oficiales (ck_010..ck_100) + ck_100_raw ==="
for ck in ck_010 ck_025 ck_050 ck_075 ck_100 ck_100_raw; do
    ck_path="${RUN_DIR}/${ck}"
    [[ -d "${ck_path}" ]] || continue
    ck_eval="${EVAL_ROOT}/${ck}"
    if [[ -d "${ck_eval}" ]] && find "${ck_eval}" -name 'results_*.json' | grep -q .; then
        echo "[Skip] ${TAG}/${ck} ya evaluado"
        continue
    fi
    echo "[lm_eval] Evaluando ${TAG}/${ck}..."
    lm_eval --model hf --model_args "pretrained=${ck_path},prefix_token_id=1,trust_remote_code=True" \
        --tasks spanislm_bpb_heldout \
        --include_path "${PG_DIR}/evals/bpb_heldout/tasks" \
        --batch_size auto \
        --output_path "${ck_eval}" >/dev/null 2>&1
    python "${PG_DIR}/evals/bpb_heldout/tools/bpb_ponderado.py" "${ck_eval}" \
        | tee "${ck_eval}/bpb_ponderado.txt"
done

echo "=== [FASE 2 V8] Resumen final ${TAG} ==="
for ck in ck_010 ck_025 ck_050 ck_075 ck_100 ck_100_raw; do
    [[ -f "${EVAL_ROOT}/${ck}/bpb_ponderado.txt" ]] || continue
    printf "%-10s -> %s\n" "${ck}" "$(tr '\n' ' ' < "${EVAL_ROOT}/${ck}/bpb_ponderado.txt")"
done
touch "${OUT_ROOT}/FULL_DONE_${TAG}"
