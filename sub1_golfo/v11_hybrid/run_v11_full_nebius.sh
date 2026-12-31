#!/usr/bin/env bash
set -euo pipefail

PRESET="${1:-V11_hybrid_20L_d512}"
TAG="${2:-${PRESET}}"
shift 2 2>/dev/null || shift 1 2>/dev/null || true

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=12
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR="${HOME}/sub1_work/inductor_cache"

WORK="${WORK:-${HOME}/sub1_work}"
PG_DIR="${PG_DIR:-${HOME}/parametro-golfo}"
OUT_ROOT="${WORK}/v11_full"
RUN_DIR="${OUT_ROOT}/${TAG}"
EVAL_ROOT="${OUT_ROOT}/evals/${TAG}"
mkdir -p "${RUN_DIR}" "${EVAL_ROOT}"

# shellcheck disable=SC1091
source "${WORK}/.venv/bin/activate"
TOK="${PG_DIR}/tokenizer/spanislm-16k-baseline/tokenizer.json"

echo "=== [FASE 2 V11] Entrenando run completo <= 2.950e17 FLOPs y <= 500k filas: ${PRESET} (${TAG}) ==="
python "${WORK}/sub1_golfo/v11_hybrid/train_v11.py" \
    --preset "${PRESET}" \
    --budget-frac 1.0 \
    --distinct-rows 500000 \
    --tokenizer "${TOK}" \
    --cache-dir "${WORK}/shard_cache" \
    --salida "${RUN_DIR}" \
    --save-extra-ck100 \
    "$@"

echo "=== [FASE 2 V11] Evaluando ck_100 (slow/fast/raw) primero -> ck_075..ck_010 ==="
for ck in ck_100 ck_100_fast ck_100_raw ck_075 ck_050 ck_025 ck_010; do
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
        --batch_size 16 \
        --output_path "${ck_eval}" >/dev/null 2>&1
    python "${PG_DIR}/evals/bpb_heldout/tools/bpb_ponderado.py" "${ck_eval}" \
        | tee "${ck_eval}/bpb_ponderado.txt"
done

echo "=== [FASE 2 V11] Resumen final ${TAG} ==="
for ck in ck_010 ck_025 ck_050 ck_075 ck_100 ck_100_fast ck_100_raw; do
    [[ -f "${EVAL_ROOT}/${ck}/bpb_ponderado.txt" ]] || continue
    printf "%-12s -> %s\n" "${ck}" "$(tr '\n' ' ' < "${EVAL_ROOT}/${ck}/bpb_ponderado.txt")"
done
touch "${OUT_ROOT}/FULL_DONE_${TAG}"
