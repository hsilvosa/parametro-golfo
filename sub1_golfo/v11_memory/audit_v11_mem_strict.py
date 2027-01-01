#!/usr/bin/env python3
"""Auditoría estricta FP32 sobre ck_100 empaquetado de Sub1-V11 + Memoria Causal Unificada (PR #149 + <eos> + safetensors)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

ck_dir = Path(sys.argv[1])
print(f"=== AUDITORÍA ESTRICTA FP32: {ck_dir} ===")

cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
assert cfg["max_position_embeddings"] == 1000, f"max_pos={cfg['max_position_embeddings']}"
assert "--" not in json.dumps(cfg.get("auto_map", {})), f"auto_map inválido: {cfg.get('auto_map')}"

sf_files = sorted(ck_dir.glob("*.safetensors"))
assert sf_files, "No safetensors!"
n_all = 0
n_float = 0
n_int = 0
n_bytes = 0
for sf in sf_files:
    n_bytes += sf.stat().st_size
    with safe_open(sf, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            n_all += t.numel()
            if t.is_floating_point():
                n_float += t.numel()
            else:
                n_int += t.numel()
print(f"  Safetensors ({len(sf_files)} shards, {n_bytes/1e9:.2f} GB): total={n_all:,} | float={n_float:,} | int_buffers={n_int:,}")

# Ejecutar auditoría FP32 estricta en CPU (34 GB RAM, sin paginación WDDM de 12 GB VRAM)
torch.set_num_threads(12)
device = torch.device("cpu")
model = AutoModelForCausalLM.from_pretrained(ck_dir, trust_remote_code=True, dtype=torch.float32).to(device).eval()

torch.manual_seed(123)
# Tomamos 2 secuencias reales del shard 0 (filas 5 y 10) para garantizar MUCHOS aciertos 3..20g + rachas verbatim!
import numpy as np
mm = np.memmap(
    "/mnt/c/Users/Usuario/Desktop/PORTFOLIO/spanishllm/sub1_golfo/v11_memory_cache/shard_0_tokens.uint16",
    dtype=np.uint16,
    mode="r",
    shape=(500_000, 1001),
)
x = torch.from_numpy(np.asarray(mm[[5, 10], :280], dtype=np.int64)).to(device)
x[:, 0] = 1
x[:, 140] = 1

with torch.no_grad():
    y_full = model(x).logits
    lse_err = torch.logsumexp(y_full.float(), dim=-1).abs().max().item()

    # 1. Prueba PR #149: cambiar tokens desde pos 145 en adelante no cambia NADA en 0..144!
    x_fut = x.clone()
    x_fut[:, 145:] = torch.randint(2, 16384, (2, 280 - 145), device=device)
    y_fut = model(x_fut).logits
    future_diff = (y_full[:, :145, :] - y_fut[:, :145, :]).abs().max().item()

    # 2. Prueba de prefijos exactos cruzando fronteras SWA-128 y <eos>
    max_pref = 0.0
    for t in (0, 1, 32, 127, 128, 139, 140, 141, 200, 255, 256, 279):
        pref = model(x[:, : t + 1]).logits[:, -1, :]
        max_pref = max(max_pref, (y_full[:, t, :] - pref).abs().max().item())

    # 3. Aislamiento estricto intra-documento (<eos>=1 en pos 140): cambiar 1..139 no afecta 140..279!
    x_doc = x.clone()
    x_doc[:, 1:140] = torch.randint(2, 16384, (2, 139), device=device)
    y_doc = model(x_doc).logits
    doc_leak = (y_full[:, 140:, :] - y_doc[:, 140:, :]).abs().max().item()

print(
    f"  [FP32 on {device}] logsumexp_err={lse_err:.2e} | future_diff(PR#149)={future_diff:.2e} | "
    f"max_prefix_diff={max_pref:.2e} | doc_leak(<eos>)={doc_leak:.2e}"
)
assert lse_err < 1e-4, f"lse_err demasiado alto: {lse_err}"
assert future_diff < 1e-4, f"future_diff demasiado alto: {future_diff}"
assert max_pref < 1e-4, f"max_prefix_diff demasiado alto: {max_pref}"
assert doc_leak < 1e-4, f"doc_leak demasiado alto: {doc_leak}"
print("=== ALL STRICT V11+MEMORY FP32 AUDITS PASSED 100% ===")
