#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

WORK="${WORK:-${HOME}/sub1_work}"
PG_DIR="${PG_DIR:-${HOME}/parametro-golfo}"
OUT_DIR="${OUT_DIR:-${WORK}/v8_isoflop_10pct}"
mkdir -p "${OUT_DIR}"

echo "=== [0] Setup entorno, parametro-golfo y verificaciones ==="
if [[ ! -d "${PG_DIR}" ]]; then
    git clone --depth 1 https://github.com/cervanteslabs/parametro-golfo.git "${PG_DIR}"
fi

if [[ ! -d "${WORK}/.venv" ]]; then
    if command -v apt-get >/dev/null 2>&1 && ! dpkg -s python3.12-dev >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev python3.12-venv || true
    fi
    if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        python3 -m venv --system-site-packages "${WORK}/.venv"
    else
        python3 -m venv "${WORK}/.venv"
    fi
fi
# shellcheck disable=SC1091
source "${WORK}/.venv/bin/activate"

python -c "import torch, transformers, lm_eval, pyarrow, safetensors; assert torch.cuda.is_available(); assert int(transformers.__version__.split('.')[0]) == 4" 2>/dev/null || {
    echo "[Setup] Instalando dependencias exactas (lm_eval==0.4.13, transformers>=4.57,<5)..."
    python -m pip install -q --upgrade pip
    if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        python -m pip install -q torch
    fi
    python -m pip install -q 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' pyarrow safetensors
}

python -c "import torch, transformers; print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| transformers:', transformers.__version__)"
python "${PG_DIR}/tokenizer/spanislm-16k-baseline/verify.py"
python "${PG_DIR}/evals/bpb_heldout/tools/verify_bpb_heldout.py"

TOK="${PG_DIR}/tokenizer/spanislm-16k-baseline/tokenizer.json"

run_iso_probe() {
    local preset="$1"
    local rdir="${OUT_DIR}/${preset}"
    local edir="${OUT_DIR}/eval_${preset}"

    if [[ -f "${edir}/bpb_ponderado.txt" ]]; then
        echo "[Skip] ${preset} ya evaluado: $(tr '\n' ' ' < "${edir}/bpb_ponderado.txt")"
        return
    fi

    echo ""
    echo "=== [SONDA IsoFLOP 10% (3.0e16 FLOPs) — ${preset}] ==="
    python "${WORK}/sub1_golfo/v8/train_v8.py" \
        --preset "${preset}" \
        --budget-frac 0.10 \
        --tokenizer "${TOK}" \
        --cache-dir "${WORK}/shard_cache" \
        --salida "${rdir}" \
        --lang-alpha 0.55 --byte-lang-beta 0.45 --wiki-boost 1.45 --lang-ramp-frac 0.55 --global-rw-norm

    echo "[lm_eval] Evaluando ${preset}/ck_100..."
    lm_eval --model hf --model_args "pretrained=${rdir}/ck_100,prefix_token_id=1,trust_remote_code=True" \
        --tasks spanislm_bpb_heldout \
        --include_path "${PG_DIR}/evals/bpb_heldout/tasks" \
        --batch_size auto \
        --output_path "${edir}" >/dev/null 2>&1

    python "${PG_DIR}/evals/bpb_heldout/tools/bpb_ponderado.py" "${edir}" | tee "${edir}/bpb_ponderado.txt"
    rm -rf "${rdir}/ck_100"
}

for p in V8_D_d512_moe32_950m V8_B_d448_1250m V8_C_d384_1550m; do
    run_iso_probe "${p}"
done

echo ""
echo "================ RESUMEN SONDAS ISOFLOP 10% (3.0e16 FLOPs) ================"
for p in V8_D_d512_moe32_950m V8_B_d448_1250m V8_C_d384_1550m; do
    if [[ -f "${OUT_DIR}/eval_${p}/bpb_ponderado.txt" ]]; then
        printf "%-24s -> %s\n" "${p}" "$(tr '\n' ' ' < "${OUT_DIR}/eval_${p}/bpb_ponderado.txt")"
    fi
done
touch "${OUT_DIR}/ISOFLOP_DONE"
