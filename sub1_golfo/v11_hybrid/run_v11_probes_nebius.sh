#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=12
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR="${HOME}/sub1_work/inductor_cache"

WORK="${WORK:-${HOME}/sub1_work}"
PG_DIR="${PG_DIR:-${HOME}/parametro-golfo}"
OUT_DIR="${OUT_DIR:-${WORK}/v11_probes}"
mkdir -p "${OUT_DIR}"

echo "=== [0] Setup entorno Blackwell (RTX PRO 6000) y verificaciones ==="
if [[ ! -d "${PG_DIR}" ]]; then
    git clone --depth 1 https://github.com/cervanteslabs/parametro-golfo.git "${PG_DIR}"
fi

if [[ ! -d "${WORK}/.venv" ]]; then
    if command -v apt-get >/dev/null 2>&1 && ! dpkg -s python3.12-dev >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev python3.12-venv || true
    fi
    if python3 -c "import torch; assert torch.cuda.is_available(); x=torch.randn(16,16,device='cuda',dtype=torch.bfloat16); (x@x).sum().item()" 2>/dev/null; then
        python3 -m venv --system-site-packages "${WORK}/.venv"
    else
        python3 -m venv "${WORK}/.venv"
    fi
fi
# shellcheck disable=SC1091
source "${WORK}/.venv/bin/activate"

python -c "
import torch, transformers, lm_eval, pyarrow, safetensors
assert torch.cuda.is_available()
assert int(transformers.__version__.split('.')[0]) == 4
x = torch.randn(16, 16, device='cuda', dtype=torch.bfloat16)
(x @ x).sum().item()
" 2>/dev/null || {
    echo "[Setup] Instalando dependencias exactas (torch CUDA Blackwell + lm_eval==0.4.13 + transformers>=4.57,<5)..."
    python -m pip install -q --upgrade pip
    if ! python -c "import torch; assert torch.cuda.is_available(); x=torch.randn(16,16,device='cuda',dtype=torch.bfloat16); (x@x).sum().item()" 2>/dev/null; then
        python -m pip install -q --index-url https://download.pytorch.org/whl/cu128 torch || python -m pip install -q torch
    fi
    python -m pip install -q 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' pyarrow safetensors
}

python -c "
import torch, transformers
import torch.nn.functional as F
print('GPU:', torch.cuda.get_device_name(0), '| cap:', torch.cuda.get_device_capability(0), '| torch:', torch.__version__, '| transformers:', transformers.__version__, '| grouped_mm:', hasattr(F, 'grouped_mm'))
"
python "${PG_DIR}/tokenizer/spanislm-16k-baseline/verify.py"
python "${PG_DIR}/evals/bpb_heldout/tools/verify_bpb_heldout.py"
python "${WORK}/sub1_golfo/v11_hybrid/test_v11.py"

TOK="${PG_DIR}/tokenizer/spanislm-16k-baseline/tokenizer.json"

eval_ck() {
    local ck_path="$1"
    local edir="$2"
    [[ -d "${ck_path}" ]] || return 0
    if [[ -f "${edir}/bpb_ponderado.txt" ]]; then
        echo "[Skip] ${edir} ya evaluado: $(tr '\n' ' ' < "${edir}/bpb_ponderado.txt")"
        return 0
    fi
    echo "[lm_eval] Evaluando ${ck_path}..."
    lm_eval --model hf --model_args "pretrained=${ck_path},prefix_token_id=1,trust_remote_code=True" \
        --tasks spanislm_bpb_heldout \
        --include_path "${PG_DIR}/evals/bpb_heldout/tasks" \
        --batch_size 16 \
        --output_path "${edir}" >/dev/null 2>&1
    python "${PG_DIR}/evals/bpb_heldout/tools/bpb_ponderado.py" "${edir}" | tee "${edir}/bpb_ponderado.txt"
}

run_probe() {
    local preset="$1"
    local rdir="${OUT_DIR}/${preset}"
    local ebase="${OUT_DIR}/eval_${preset}"

    if [[ -f "${ebase}_slow/bpb_ponderado.txt" ]]; then
        echo "[Skip] ${preset} ya completado"
        return
    fi

    echo ""
    echo "=== [SONDA A/B CONTROLADA 6.78% (2.00e16 FLOPs, 105k filas) — ${preset}] ==="
    python "${WORK}/sub1_golfo/v11_hybrid/train_v11.py" \
        --preset "${preset}" \
        --budget-frac 0.0678 \
        --distinct-rows 105000 \
        --tokenizer "${TOK}" \
        --cache-dir "${WORK}/shard_cache" \
        --salida "${rdir}" \
        --save-extra-ck100

    eval_ck "${rdir}/ck_100"      "${ebase}_slow"
    eval_ck "${rdir}/ck_100_fast" "${ebase}_fast"
    eval_ck "${rdir}/ck_100_raw"  "${ebase}_raw"
    rm -rf "${rdir}/ck_100" "${rdir}/ck_100_fast" "${rdir}/ck_100_raw"
}

# 1) Primero P11_hybrid_v11 (verifica Blackwell + SWA + mHC-4 + MoE-128 + EngramLogit + IndHead de inmediato)
# 2) Luego P11_control_std (exacto IsoFLOP 2.00e16 sin innovaciones V11)
for p in P11_hybrid_v11 P11_control_std; do
    run_probe "${p}"
done

echo ""
echo "================ RESUMEN SONDA A/B V11 (2.00e16 IsoFLOP, 105k filas) ================"
for p in P11_hybrid_v11 P11_control_std; do
    for v in slow fast raw; do
        f="${OUT_DIR}/eval_${p}_${v}/bpb_ponderado.txt"
        [[ -f "${f}" ]] && printf "%-22s -> %s\n" "${p}/${v}" "$(tr '\n' ' ' < "${f}")"
    done
done
touch "${OUT_DIR}/PROBES_DONE"
