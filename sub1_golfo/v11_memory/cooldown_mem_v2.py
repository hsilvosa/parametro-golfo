#!/usr/bin/env python3
r"""Idea 2: Cooldown conjunto consciente de memoria (capas 16..19 + cabeza + puntero + compuerta) sobre ck_100.

Ejecuta 100 % en local (RTX 3060 12 GB, $0) consumiendo únicamente el margen libre de FLOPs estrictamente < 3.000e17:
  - Continúa estrictamente en orden secuencial desde la fila 265.000 del shard 0 (`rows [265.000, 265.000 + steps*batch)`).
  - Usa un índice Suffix-Trie out-of-index `[0, 498.000) \ [start_row, end_row)` para que TODA fila de entrenamiento
    y TODA fila de validación `[499.600, 500.000)` estén estrictamente fuera del índice (0 data leakage).
  - Congela capas 0..15 y todas las tablas hash dispersas bajo `torch.no_grad()` (BF16).
  - Entrena en FP32 las capas superiores 16..19 (512 expertos MoE + SWA/Global + mHC) + engrams[18]/post_engram densos +
    head + engram_logit_head denso + puntero/compuertas + `corpus_memory` (gate bayesiana + alpha/discount).
  - Loss conjunto `mix_weight * NLL_mix + (1 - mix_weight) * NLL_net` con ponderación de dominio Fase 3 (40/20/20/20 x byte + wiki).
  - Mide FLOPs reales del paso parcial con `FlopCounterMode (SDPBackend.MATH, ctx=1000)` y verifica equivalencia Step-0.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sub1_golfo.v11_memory.modeling_v11 import FineGrainedMoEV11, Sub1V11ForCausalLM, doc_ids_from_eos, rms_norm
from sub1_golfo.v11_hybrid.train_v11 import build_row_weights
from sub1_golfo.v11_memory.configuration_v11_mem import Sub1V11MemConfig
from sub1_golfo.v11_memory.fit_and_eval_mem import (
    load_index_into_module,
    pack_hf_checkpoint,
    read_index_shapes,
    run_lm_eval,
)
from sub1_golfo.v11_memory.modeling_v11_mem import (
    CorpusSuffixMemoryModule,
    Sub1V11MemForCausalLM,
    _causal_doc_ema,
)

BASE_REAL_FLOPS_V11 = 2.8991e17        # FlopCounterMode real + NorMuon V4 + reserva (PR #272)
BASE_ANALYTICAL_FLOPS_V11 = 2.9278e17  # Declarado estricto en envio.json (PR #272)
FLOPS_BUDGET = 3.000e17


def _fast_dispatch_experts_loop(
    self: FineGrainedMoEV11,
    x_flat: torch.Tensor,
    flat_exp: torch.Tensor,
    top_w: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Bit-idéntico a _dispatch_experts_loop, pero usa unbind(0) una sola vez para evitar 128x select_backward (5,4 GB/matriz)."""
    n_tok = x_flat.shape[0]
    flat_w = top_w.reshape(-1, 1)
    tok_ids = (
        torch.arange(n_tok, device=x_flat.device)
        .unsqueeze(1)
        .expand(n_tok, self.top_k)
        .reshape(-1)
    )
    order = torch.argsort(flat_exp, stable=False)
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    offsets = counts.cumsum(0).tolist()
    routed_flat = torch.zeros_like(x_flat)
    w_up_slices = self.w_up.to(x_flat.dtype).unbind(0)
    w_dn_slices = self.w_down.to(x_flat.dtype).unbind(0)
    start = 0
    for e_id, end in enumerate(offsets):
        if end <= start:
            continue
        sel_tok = sorted_tok[start:end]
        inp_e = x_flat.index_select(0, sel_tok)
        h_e = inp_e @ w_up_slices[e_id]
        h_e = self.expert_act(h_e) if self.expert_act is not None else F.relu(h_e).square()
        y_e = (h_e @ w_dn_slices[e_id]) * sorted_w[start:end]
        routed_flat.index_add_(0, sel_tok, y_e)
        start = end
    return routed_flat


FineGrainedMoEV11._dispatch_experts_loop = _fast_dispatch_experts_loop  # type: ignore[method-assign]


def configure_partial_trainability(model: Sub1V11MemForCausalLM, unfreeze_from: int = 16) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Congela capas 0..unfreeze_from-1 y tablas dispersas en BF16; promueve la cola entrenable a FP32."""
    # Primero todo congelado en BF16 (excepto buffers enteros que nunca se castean)
    for p in model.parameters():
        p.requires_grad_(False)
        if p.is_floating_point():
            p.data = p.data.to(torch.bfloat16)

    backbone_params: list[nn.Parameter] = []
    gate_params: list[nn.Parameter] = []

    def _enable_module(mod: nn.Module | None, skip_embeddings: bool = True, bucket: list[nn.Parameter] = backbone_params) -> None:
        if mod is None:
            return
        for name, sub in mod.named_modules():
            if skip_embeddings and isinstance(sub, nn.Embedding):
                continue
            for p_name, p in sub.named_parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.to(torch.float32)
                    p.requires_grad_(True)
                    bucket.append(p)

    # 1. Capas superiores unfreeze_from..19 (MoE + Atención + mHC + CanonConv + ple_proj/gate; ple_emb congelado)
    for l_idx in range(unfreeze_from, len(model.layers)):
        _enable_module(model.layers[l_idx], skip_embeddings=True, bucket=backbone_params)

    # 2. Engrams dentro de [unfreeze_from..19] y post_engram (solo proyecciones densas w_k, w_v, gate_bias, dw_weight)
    for k_str, eg in model.engrams.items():
        if int(k_str) >= unfreeze_from:
            _enable_module(eg, skip_embeddings=True, bucket=backbone_params)
    _enable_module(model.post_engram, skip_embeddings=True, bucket=backbone_params)

    # 3. Readout / mHC salida / cabeza / Engram-to-Logits denso / calibración / puntero / sufijos
    for p in (model.mhc_out_weights, model.readout_weights, model.calib_a, model.calib_b):
        if p is not None:
            p.data = p.data.to(torch.float32)
            p.requires_grad_(True)
            backbone_params.append(p)

    _enable_module(model.head, skip_embeddings=True, bucket=backbone_params)
    _enable_module(model.engram_logit_head, skip_embeddings=True, bucket=backbone_params)

    for attr in (
        "ptr_proj",
        "ptr_mid_proj",
        "out_gate",
        "suf_stat_gate",
    ):
        _enable_module(getattr(model, attr, None), skip_embeddings=True, bucket=backbone_params)

    for attr in (
        "ptr_log_temp",
        "ptr_dist_bias",
        "ptr_freq_scale",
        "ptr_lex_bias",
        "suf_recency",
        "suf_discount_logit",
        "suf_long_log_w",
        "suf_canon_log_w",
    ):
        p = getattr(model, attr, None)
        if p is not None:
            p.data = p.data.to(torch.float32)
            p.requires_grad_(True)
            backbone_params.append(p)

    # 4. Compuerta bayesiana + suavizado de corpus_memory
    assert model.corpus_memory is not None
    _enable_module(model.corpus_memory, skip_embeddings=True, bucket=gate_params)

    # Deduplicar por id preservando orden
    seen: set[int] = set()
    uniq_bb: list[nn.Parameter] = []
    for p in backbone_params:
        if id(p) not in seen:
            seen.add(id(p))
            uniq_bb.append(p)
    uniq_gt: list[nn.Parameter] = []
    for p in gate_params:
        if id(p) not in seen:
            seen.add(id(p))
            uniq_gt.append(p)
    return uniq_bb, uniq_gt


@torch.no_grad()
def forward_frozen_prefix(
    model: Sub1V11MemForCausalLM,
    ids: torch.Tensor,
    unfreeze_from: int = 16,
) -> dict[str, Any]:
    """Ejecuta embeddings + lex/morph/ROSA + capas congeladas 0..unfreeze_from-1 en un lote grande (amortiza MoE loop!)."""
    c = model.cfg
    b, t = ids.shape
    model._ensure_buffers(t, ids.device)
    assert model._tri is not None and model._cos is not None and model._sin is not None
    eos = c.eos_token_id
    doc_id = doc_ids_from_eos(ids, eos)
    not_eos = ids.ne(eos)

    allowed = (doc_id[:, :, None] == doc_id[:, None, :]) & model._tri[:t, :t]
    allowed_sdpa = allowed
    allowed_ptr = allowed & not_eos[:, None, :]
    precomp = model._causal_suffix_masks(ids, allowed_ptr)

    x = model.tokens(ids)
    if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
        x = x.to(torch.get_autocast_dtype(x.device.type))
    x = rms_norm(x, model.eps)

    if t > 1:
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + model.lag.to(x.dtype) * prev_x * not_eos.unsqueeze(-1).to(x.dtype)
    if model.lag2 is not None and t > 2:
        prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
        prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
        valid2 = not_eos & prev1_id.ne(eos)
        x = x + model.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1).to(x.dtype)

    canon_ids = model.canon_map[ids]
    suf3_ids = model.suf3_map[ids]
    pre3_ids = model.pre3_map[ids]
    suf4_ids = model.suf4_map[ids]

    if model.morph_proj is not None and model.morph_gate is not None and model.morph_suf3 is not None:
        m_cat = torch.cat(
            (
                model.morph_suf3(suf3_ids).to(x.dtype),
                model.morph_pre3(pre3_ids).to(x.dtype),
                model.morph_suf4(suf4_ids).to(x.dtype),
            ),
            dim=-1,
        )
        m_vec = rms_norm(model.morph_proj(rms_norm(m_cat, model.eps)), model.eps)
        x = x + m_vec * torch.sigmoid(model.morph_gate(x) - 1.5) * not_eos.unsqueeze(-1).to(x.dtype)

    if c.lex_v6_tables > 0 and model.lex_v6_proj is not None and model.lex_v6_gates is not None:
        ids64 = ids.to(torch.int64)
        cid64 = canon_ids.to(torch.int64)
        s3 = suf3_ids.to(torch.int64)
        p3 = pre3_ids.to(torch.int64)
        s4 = suf4_ids.to(torch.int64)

        same1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & not_eos if t > 1 else torch.zeros_like(not_eos)
        same2 = same1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False) if t > 2 else torch.zeros_like(not_eos)
        same3 = same2 & F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False) if t > 3 else torch.zeros_like(not_eos)
        same4 = same3 & F.pad(doc_id[:, 4:] == doc_id[:, :-4], (4, 0), value=False) if t > 4 else torch.zeros_like(not_eos)

        prev1 = F.pad(ids64[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(ids64, eos)
        prev2 = F.pad(ids64[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(ids64, eos)
        c1 = F.pad(cid64[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(cid64, eos)
        c2 = F.pad(cid64[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(cid64, eos)
        c3 = F.pad(cid64[:, :-3], (3, 0), value=eos).masked_fill(~same3, eos) if t > 3 else torch.full_like(cid64, eos)
        c4 = F.pad(cid64[:, :-4], (4, 0), value=eos).masked_fill(~same4, eos) if t > 4 else torch.full_like(cid64, eos)
        s3_p1 = F.pad(s3[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s3, eos)
        s4_p1 = F.pad(s4[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s4, eos)

        raw_hashes = (
            (prev1 * 40503 + ids64),
            (prev2 * 68917 + prev1 * 31337 + ids64),
            (c1 * 32771 + cid64),
            (c2 * 68917 + c1 * 31337 + cid64),
            (c3 * 131071 + c2 * 68917 + c1 * 31337 + cid64),
            (c4 * 19349663 + c3 * 131071 + c2 * 68917 + c1 * 31337 + cid64),
            (c2 * 73856093 + cid64 * 19349663 + 997),
            (s3_p1 * 49979687 + s3 * 92821 + 17),
            (s3_p1 * 83492791 + p3 * 15485863 + s3 * 1000003),
            (s4_p1 * 32452843 + s4 * 64513 + 31337),
        )
        g_lex = torch.sigmoid(model.lex_v6_gates(x) - 1.5).to(x.dtype)
        parts = [
            rms_norm(tbl(h_idx % mod).to(x.dtype), model.eps) * g_lex[..., k : k + 1]
            for k, (tbl, mod, h_idx) in enumerate(zip(model.lex_v6_embs, model.lex_v6_mods, raw_hashes))
        ]
        x = x + model.lex_v6_proj(torch.cat(parts, dim=-1))

    if c.rosa_layer0 and model.rosa_scale is not None and model.rosa_gate is not None:
        x = model._rosa0_inject(ids, x, precomp)

    cos = model._cos[:, :, :t].to(x.dtype)
    sin = model._sin[:, :, :t].to(x.dtype)
    sdpa_mask = allowed_sdpa.unsqueeze(1) if c.intra_doc_mask else None
    x_s = x.unsqueeze(-2).expand(b, t, c.mhc_streams, model.d).clone() if c.mhc_streams > 1 else x

    v0: torch.Tensor | None = None
    h_mid = x
    mid_idx = min(c.pointer_mid_layer, model.n_eff_layers - 1)
    readout_acc: torch.Tensor | None = None

    for idx_l in range(unfreeze_from):
        blk = model.layers[idx_l]
        if idx_l in model.engram_layer_set:
            if c.mhc_streams > 1:
                h_cur = x_s.mean(dim=-2)
                h_eg = model.engrams[str(idx_l)](h_cur, canon_ids, ids, doc_id)
                x_s = x_s + (h_eg - h_cur).unsqueeze(-2)
            else:
                x_s = model.engrams[str(idx_l)](x_s, canon_ids, ids, doc_id)
        if idx_l == model.rosa_mid_idx and model.rosa2_scale is not None and model.rosa2_gate is not None:
            if c.mhc_streams > 1:
                h_cur = x_s.mean(dim=-2)
                h_r2 = model._rosa2_inject(h_cur, canon_ids, precomp)
                x_s = x_s + (h_r2 - h_cur).unsqueeze(-2)
            else:
                x_s = model._rosa2_inject(x_s, canon_ids, precomp)

        x_s, v0, _ = blk(
            x_s, cos, sin, doc_id, ids, v0=v0, attn_mask=sdpa_mask, pad_keep=None, router_row_weights=None
        )
        h_layer = x_s.mean(dim=-2) if c.mhc_streams > 1 else x_s
        if idx_l == mid_idx:
            h_mid = rms_norm(h_layer, model.eps)
        if model.readout_weights is not None:
            contrib = model.readout_weights[idx_l].to(h_layer.dtype) * rms_norm(h_layer, model.eps)
            readout_acc = contrib if readout_acc is None else (readout_acc + contrib)

    return {
        "x_s": x_s,
        "v0": v0,
        "h_mid": h_mid,
        "readout_acc": readout_acc,
        "doc_id": doc_id,
        "canon_ids": canon_ids,
        "suf3_ids": suf3_ids,
        "suf4_ids": suf4_ids,
        "allowed_ptr": allowed_ptr,
        "sdpa_mask": sdpa_mask,
        "precomp": precomp,
        "cos": cos,
        "sin": sin,
    }


def forward_trainable_tail(
    model: Sub1V11MemForCausalLM,
    ids: torch.Tensor,
    y: torch.Tensor,
    raw: dict[str, torch.Tensor],
    prefix: dict[str, Any],
    sl: slice | None = None,
    unfreeze_from: int = 16,
    router_row_weights: torch.Tensor | None = None,
    use_ckpt: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ejecuta capas entrenables unfreeze_from..19 + cabeza + puntero sobre una rebanada `sl` del prefijo congelado."""
    c = model.cfg
    b, t = ids.shape
    mid_idx = min(c.pointer_mid_layer, model.n_eff_layers - 1)

    def _sl(x: torch.Tensor | None) -> torch.Tensor | None:
        if x is None:
            return None
        return (x[sl] if sl is not None else x).detach()

    x_s = _sl(prefix["x_s"])
    assert x_s is not None
    v0 = _sl(prefix["v0"])
    h_mid = _sl(prefix["h_mid"])
    assert h_mid is not None
    readout_acc = _sl(prefix["readout_acc"])
    doc_id = _sl(prefix["doc_id"])
    assert doc_id is not None
    canon_ids = _sl(prefix["canon_ids"])
    assert canon_ids is not None
    suf3_ids = _sl(prefix["suf3_ids"])
    assert suf3_ids is not None
    suf4_ids = _sl(prefix["suf4_ids"])
    assert suf4_ids is not None
    allowed_ptr = _sl(prefix["allowed_ptr"])
    assert allowed_ptr is not None
    sdpa_mask = _sl(prefix["sdpa_mask"])
    precomp = tuple(p[sl] if sl is not None else p for p in prefix["precomp"])
    cos = prefix["cos"]
    sin = prefix["sin"]

    balance = x_s.new_zeros((), dtype=torch.float32)
    n_moe = 0
    for idx_l in range(unfreeze_from, model.n_eff_layers):
        blk = model.layers[idx_l]
        if idx_l in model.engram_layer_set:
            if c.mhc_streams > 1:
                h_cur = x_s.mean(dim=-2)
                h_eg = model.engrams[str(idx_l)](h_cur, canon_ids, ids, doc_id)
                x_s = x_s + (h_eg - h_cur).unsqueeze(-2)
            else:
                x_s = model.engrams[str(idx_l)](x_s, canon_ids, ids, doc_id)
        if use_ckpt and torch.is_grad_enabled():
            def _run_blk(
                _xs: torch.Tensor,
                _v0: torch.Tensor,
                _blk: nn.Module = blk,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return _blk(
                    _xs, cos, sin, doc_id, ids, v0=_v0, attn_mask=sdpa_mask, pad_keep=None,
                    router_row_weights=router_row_weights,
                )
            x_s, v0, bl = grad_checkpoint(_run_blk, x_s, v0, use_reentrant=False)
        else:
            x_s, v0, bl = blk(
                x_s, cos, sin, doc_id, ids, v0=v0, attn_mask=sdpa_mask, pad_keep=None,
                router_row_weights=router_row_weights,
            )
        h_layer = x_s.mean(dim=-2) if c.mhc_streams > 1 else x_s
        if idx_l == mid_idx:
            h_mid = rms_norm(h_layer, model.eps)
        if model.readout_weights is not None:
            contrib = model.readout_weights[idx_l].to(h_layer.dtype) * rms_norm(h_layer, model.eps)
            readout_acc = contrib if readout_acc is None else (readout_acc + contrib)
        if blk.is_moe:
            balance = balance + bl
            n_moe += 1

    if model.mhc_out_weights is not None and c.mhc_streams > 1:
        ow = F.softmax(model.mhc_out_weights.float(), dim=-1).to(x_s.dtype)
        x_out = (ow.view(1, 1, c.mhc_streams, 1) * x_s).sum(dim=-2)
    else:
        x_out = x_s

    if readout_acc is not None:
        x_out = x_out + readout_acc
    if model.post_engram is not None:
        x_out = model.post_engram(x_out, canon_ids, ids, doc_id)
    h_final = rms_norm(x_out, model.eps)

    logits = model._compute_logits(h_final, ids, canon_ids, suf3_ids, suf4_ids, doc_id)
    log_z = logits.logsumexp(dim=-1)
    suf_w, suf_toks, has_suf, v5_feats, (m1_p, m2_p, m3_p) = model._suffix_branches(ids, canon_ids, precomp)
    strict_prev = precomp[3]
    cont_toks = precomp[-1]
    copy_h, mix_probs, null_h = model._pointer_mix(
        h_final, h_mid, ids, doc_id, allowed_ptr, strict_prev, has_suf, v5_feats, m1_p, m2_p, m3_p
    )

    # 1. Probabilidad exacta del target p_net_y [B, T] con gradiente completo (cero scatter_add [B,T,V] en autograd!)
    ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    w_gen = mix_probs[..., 0]
    w_suf = mix_probs[..., 1 + model.ph :]
    p_cpy = torch.zeros_like(w_gen)

    if model.ph > 0 and copy_h is not None:
        w_ptr = mix_probs[..., 1 : 1 + model.ph]
        if null_h is not None:
            w_gen = w_gen + (w_ptr * null_h.transpose(1, 2)).sum(dim=-1)
        id_eq = (ids[:, None, :] == y[:, :, None]).float()
        if model.use_ind_head:
            w_dir = w_ptr[..., :3].transpose(1, 2).unsqueeze(-1)
            p_cpy = p_cpy + (w_dir * copy_h[:, :3] * id_eq.unsqueeze(1)).sum(dim=(1, 3))
            ind_eq = (cont_toks[:, None, :] == y[:, :, None]).float()
            p_cpy = p_cpy + (w_ptr[..., 3].unsqueeze(-1) * copy_h[:, 3] * ind_eq).sum(dim=-1)
        else:
            p_cpy = p_cpy + (w_ptr.transpose(1, 2).unsqueeze(-1) * copy_h * id_eq.unsqueeze(1)).sum(dim=(1, 3))

    cont_eq = (suf_toks == y[:, None, :, None]).float()
    p_cpy = p_cpy + (w_suf.transpose(1, 2).unsqueeze(-1) * suf_w * cont_eq).sum(dim=(1, 3))
    p_net_y = (w_gen * (-ce).exp() + p_cpy).clamp_min(1e-30)

    # 2. Features diagnósticas en no_grad usando scatter_add_ in-place (liberado antes de backward)
    with torch.no_grad():
        gen_p = F.softmax(logits.detach(), dim=-1)
        probs_d = mix_probs[..., 0:1].detach() * gen_p
        if model.ph > 0 and copy_h is not None:
            w_ptr_d = mix_probs[..., 1 : 1 + model.ph].detach()
            copy_d = copy_h.detach()
            if null_h is not None:
                probs_d.add_((w_ptr_d * null_h.detach().transpose(1, 2)).sum(dim=-1, keepdim=True) * gen_p)
            if model.use_ind_head:
                cpy_dir = (w_ptr_d[..., :3].transpose(1, 2).unsqueeze(-1) * copy_d[:, :3]).sum(dim=1)
                cpy_ind = w_ptr_d[..., 3].unsqueeze(-1) * copy_d[:, 3]
                probs_d.scatter_add_(-1, ids.unsqueeze(1).expand_as(cpy_dir), cpy_dir)
                probs_d.scatter_add_(-1, cont_toks.unsqueeze(1).expand_as(cpy_ind), cpy_ind)
            else:
                cpy_total = (w_ptr_d.transpose(1, 2).unsqueeze(-1) * copy_d).sum(dim=1)
                probs_d.scatter_add_(-1, ids.unsqueeze(1).expand_as(cpy_total), cpy_total)
        suf_probs = (w_suf.detach().transpose(1, 2).unsqueeze(-1) * suf_w.detach()).permute(0, 2, 1, 3).reshape(b, t, -1)
        suf_idx = suf_toks.permute(0, 2, 1, 3).reshape(b, t, -1)
        probs_d.scatter_add_(-1, suf_idx, suf_probs)
        probs_d.clamp_min_(1e-30)

        v = probs_d.size(-1)
        net_ent = -(probs_d * probs_d.log()).sum(dim=-1) / math.log(float(v))
        net_top1 = probs_d.max(dim=-1).values
        p_net_prev = (
            torch.gather(probs_d[:, :-1, :], dim=-1, index=ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            if t > 1
            else None
        )
        band_toks_l = raw["band_toks"].long()
        p_net_gather = torch.gather(
            probs_d.unsqueeze(0).expand(band_toks_l.size(0), b, t, v),
            dim=-1,
            index=band_toks_l,
        )
        del probs_d, gen_p

    diag = {
        "net_ent": net_ent,
        "net_top1": net_top1,
        "p_net_prev": p_net_prev,
        "p_net_gather": p_net_gather,
    }
    return p_net_y, diag, log_z, doc_id, balance / max(1, n_moe)


def forward_v11_partial(
    model: Sub1V11MemForCausalLM,
    ids: torch.Tensor,
    y: torch.Tensor,
    raw: dict[str, torch.Tensor],
    unfreeze_from: int = 16,
    router_row_weights: torch.Tensor | None = None,
    use_ckpt: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None], torch.Tensor, torch.Tensor, torch.Tensor]:
    prefix = forward_frozen_prefix(model, ids, unfreeze_from=unfreeze_from)
    return forward_trainable_tail(
        model, ids, y, raw, prefix, sl=None, unfreeze_from=unfreeze_from,
        router_row_weights=router_row_weights, use_ckpt=use_ckpt,
    )


def memory_mix_target_nll(
    mem: CorpusSuffixMemoryModule,
    ids: torch.Tensor,
    y: torch.Tensor,
    doc_id: torch.Tensor,
    p_net_y: torch.Tensor,
    diag: dict[str, torch.Tensor | None],
    raw: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cálculo exacto y eficiente de NLL_mix y NLL_net por token [B, T] con gradiente en p_net_y y mem."""
    b, t = ids.shape
    dev = ids.device

    net_ent = diag["net_ent"]
    net_top1 = diag["net_top1"]
    p_net_prev = diag["p_net_prev"]
    p_net_gather = diag["p_net_gather"]
    assert net_ent is not None and net_top1 is not None and p_net_gather is not None
    band_toks = raw["band_toks"].long()

    band_cnts = raw["band_cnts"].float()
    band_B = raw["band_B"].float()
    band_U = raw["band_U"].float()
    best_long_len = raw["best_long_len"].float()
    verb_streak = raw["verb_streak"].float()

    alphas = F.softplus(mem.alpha_raw.float()).view(mem.NUM_BANDS, 1, 1, 1)
    discounts = (0.85 * torch.sigmoid(mem.discount_logit.float())).view(mem.NUM_BANDS, 1, 1, 1)

    has_b = band_B > 0.0
    pos_cnt = band_cnts > 0.0
    num = torch.where(pos_cnt, (band_cnts - discounts).clamp_min(0.0), torch.zeros_like(band_cnts))
    denom = (band_B.unsqueeze(-1) + alphas).clamp_min(1e-6)
    p_tilde = torch.where(has_b.unsqueeze(-1), num / denom, torch.zeros_like(num))
    M_o = p_tilde.sum(dim=-1).clamp(0.0, 1.0)

    agree_o = (p_tilde * p_net_gather).sum(dim=-1)
    top1_o = p_tilde.max(dim=-1).values
    div_o = torch.where(has_b, band_U / band_B.clamp_min(1.0), torch.zeros_like(band_U))

    pos_t = torch.arange(t, device=dev, dtype=torch.long).unsqueeze(0).expand(b, t)
    doc_start_mask = torch.zeros((b, t), device=dev, dtype=torch.bool)
    doc_start_mask[:, 0] = True
    if t > 1:
        doc_start_mask[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
    last_ds = torch.where(doc_start_mask, pos_t, torch.zeros_like(pos_t)).cummax(dim=-1).values
    pos_in_doc = torch.log1p((pos_t - last_ds).float()) / 7.0

    prev_llr_short = torch.zeros((b, t), device=dev, dtype=torch.float32)
    prev_llr_long = torch.zeros((b, t), device=dev, dtype=torch.float32)
    prev_hit_long = torch.zeros((b, t), device=dev, dtype=torch.float32)
    prev_was_long = torch.zeros((b, t), device=dev, dtype=torch.float32)

    if t > 1 and p_net_prev is not None:
        same_prev = doc_id[:, 1:] == doc_id[:, :-1]
        obs_x = ids[:, 1:]
        tok_prev = band_toks[:, :, :-1, :]
        pt_prev = p_tilde[:, :, :-1, :]
        M_prev = M_o[:, :, :-1]
        has_prev = has_b[:, :, :-1]
        eq_obs = (tok_prev == obs_x[None, :, :, None]) & (pt_prev > 0.0)
        p_mem_obs = (pt_prev * eq_obs.float()).sum(dim=-1)
        p_diag = p_mem_obs + (1.0 - M_prev) * p_net_prev.unsqueeze(0)

        has_short = has_prev[:4].any(dim=0) & same_prev
        ord_idx_s = (has_prev[:4].float() * torch.arange(1, 5, device=dev).view(4, 1, 1)).argmax(dim=0)
        p_s_prev = torch.gather(p_diag[:4], dim=0, index=ord_idx_s.unsqueeze(0)).squeeze(0)
        llr_s = (p_s_prev.clamp_min(1e-6).log() - p_net_prev.clamp_min(1e-6).log()).clamp(-6.0, 6.0)
        prev_llr_short[:, 1:] = torch.where(has_short, llr_s, torch.zeros_like(llr_s))

        has_long = has_prev[4:6].any(dim=0) & same_prev
        use_b5 = has_prev[5]
        p_l_prev = torch.where(use_b5, p_diag[5], p_diag[4])
        llr_l = (p_l_prev.clamp_min(1e-6).log() - p_net_prev.clamp_min(1e-6).log()).clamp(-6.0, 6.0)
        prev_llr_long[:, 1:] = torch.where(has_long, llr_l, torch.zeros_like(llr_l))
        prev_was_long[:, 1:] = has_long.float()

        top1_idx_4 = pt_prev[4].argmax(dim=-1, keepdim=True)
        top1_tok_4 = torch.gather(tok_prev[4], dim=-1, index=top1_idx_4).squeeze(-1)
        top1_idx_5 = pt_prev[5].argmax(dim=-1, keepdim=True)
        top1_tok_5 = torch.gather(tok_prev[5], dim=-1, index=top1_idx_5).squeeze(-1)
        top1_tok_l = torch.where(use_b5, top1_tok_5, top1_tok_4)
        prev_hit_long[:, 1:] = (has_long & (top1_tok_l == obs_x)).float()

    ema_llr_s_fast = _causal_doc_ema(prev_llr_short, doc_id, 0.50)
    ema_llr_s_slow = _causal_doc_ema(prev_llr_short, doc_id, 0.80)
    ema_llr_l_fast = _causal_doc_ema(prev_llr_long, doc_id, 0.60)
    ema_llr_l_slow = _causal_doc_ema(prev_llr_long, doc_id, 0.85)
    ema_hit_l = _causal_doc_ema(prev_hit_long, doc_id, 0.75)

    feat_list = [net_ent, net_top1, pos_in_doc, has_b.any(dim=0).float()]
    for o in range(mem.NUM_BANDS):
        feat_list.extend(
            [
                has_b[o].float(),
                (band_B[o] == 1.0).float(),
                torch.log1p(band_B[o]) / 10.0,
                M_o[o],
                div_o[o],
                top1_o[o],
                agree_o[o],
            ]
        )
    feat_list.extend(
        [
            best_long_len / 20.0,
            (best_long_len >= 8.0).float(),
            (best_long_len >= 12.0).float(),
            torch.log1p(verb_streak) / 3.0,
            (verb_streak >= 1.0).float(),
            (verb_streak >= 3.0).float(),
            prev_llr_short / 6.0,
            ema_llr_s_fast / 6.0,
            ema_llr_s_slow / 6.0,
            prev_llr_long / 6.0,
            ema_llr_l_fast / 6.0,
            ema_llr_l_slow / 6.0,
            ema_hit_l,
            prev_was_long,
        ]
    )
    feats = torch.stack(feat_list, dim=-1)

    g_logits = mem.gate_net(mem.gate_norm(feats.to(mem.gate_norm.weight.dtype))).float()
    band_absent = torch.cat([torch.zeros((b, t, 1), device=dev, dtype=torch.bool), ~has_b.permute(1, 2, 0)], dim=-1)
    g_logits = g_logits.masked_fill(band_absent, -1e9)
    w = F.softmax(g_logits, dim=-1)

    w_net = w[..., 0]
    w_mem = w[..., 1:].permute(2, 0, 1)  # [6, B, T]
    net_scale = w_net + (w_mem * (1.0 - M_o)).sum(dim=0)

    eq_y = (band_toks == y[None, :, :, None]) & (p_tilde > 0.0)
    p_mem_y = (p_tilde * eq_y.float()).sum(dim=-1)
    p_final_y = p_net_y * net_scale + (w_mem * p_mem_y).sum(dim=0)

    nll_mix_tok = -p_final_y.clamp_min(1e-30).log()
    nll_net_tok = -p_net_y.clamp_min(1e-30).log()
    return nll_mix_tok, nll_net_tok


def move_index_buffers(mem: CorpusSuffixMemoryModule, target_device: torch.device) -> None:
    """Mueve los buffers enteros del índice a CPU o GPU manteniendo los parámetros entrenables en GPU."""
    for name, buf in list(mem.named_buffers()):
        if not buf.is_floating_point():
            setattr(mem, name, buf.to(target_device))


def eval_validation(
    model: Sub1V11MemForCausalLM,
    tok_mm: np.memmap,
    val_rows: np.ndarray,
    val_rw_bpb: np.ndarray,
    unfreeze_from: int,
    device: torch.device,
    microbatch: int = 4,
    precomputed_raw: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[float, float, float]:
    """Evalúa NLL_mix (ponderada BPB), NLL_mix (sin peso) y NLL_net (ponderada BPB) sobre val_rows."""
    model.eval()
    assert model.corpus_memory is not None
    sum_mix_w = 0.0
    sum_mix_u = 0.0
    sum_net_w = 0.0
    sum_w = 0.0
    n_tot = 0

    with torch.no_grad():
        for bi, s0 in enumerate(range(0, len(val_rows), microbatch)):
            s1 = min(len(val_rows), s0 + microbatch)
            r_idx = val_rows[s0:s1]
            arr = np.asarray(tok_mm[r_idx], dtype=np.int64)
            full = torch.from_numpy(arr).to(device)
            inp = full[:, :-1]
            tgt = full[:, 1:]
            doc_id = doc_ids_from_eos(inp, 1)
            raw = (
                {k: v.to(device) for k, v in precomputed_raw[bi].items()}
                if precomputed_raw is not None
                else model.corpus_memory.extract_raw_bands(inp, doc_id)
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p_net_y, diag, _, doc_id2, _ = forward_v11_partial(model, inp, tgt, raw, unfreeze_from=unfreeze_from)
            nll_m, nll_n = memory_mix_target_nll(model.corpus_memory, inp, tgt, doc_id2, p_net_y, diag, raw)
            rm = nll_m.mean(dim=-1).cpu().numpy()
            rn = nll_n.mean(dim=-1).cpu().numpy()
            rw = val_rw_bpb[s0:s1]
            sum_mix_w += float((rm * rw).sum())
            sum_mix_u += float(rm.sum())
            sum_net_w += float((rn * rw).sum())
            sum_w += float(rw.sum())
            n_tot += len(r_idx)

    return sum_mix_w / max(sum_w, 1e-12), sum_mix_u / max(n_tot, 1), sum_net_w / max(sum_w, 1e-12)


def measure_real_step_flops(
    model: Sub1V11MemForCausalLM,
    unfreeze_from: int,
    device: torch.device,
) -> int:
    """Mide con FlopCounterMode (SDPBackend.MATH, B=1, T=1000) los FLOPs reales por token del paso parcial fwd+bwd."""
    model.eval()
    assert model.corpus_memory is not None
    x = torch.randint(2, model.cfg.vocab_size, (1, 1000), device=device, dtype=torch.long)
    y = torch.randint(2, model.cfg.vocab_size, (1, 1000), device=device, dtype=torch.long)
    x[:, 0] = 1
    doc_id = doc_ids_from_eos(x, 1)
    with torch.no_grad():
        raw = model.corpus_memory.extract_raw_bands(x, doc_id)

    for p in model.parameters():
        p.grad = None

    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fcm:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p_net_y, diag, log_z, doc_id2, bal = forward_v11_partial(model, x, y, raw, unfreeze_from=unfreeze_from)
            nll_m, nll_n = memory_mix_target_nll(model.corpus_memory, x, y, doc_id2, p_net_y, diag, raw)
            loss = 0.75 * nll_m.mean() + 0.25 * nll_n.mean() + 0.005 * bal + 1e-4 * log_z.square().mean()
            loss.backward()

    for p in model.parameters():
        p.grad = None
    flops_per_row = int(fcm.get_total_flops())
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return flops_per_row


def verify_step0_equivalence(
    model: Sub1V11MemForCausalLM,
    tok_mm: np.memmap,
    unfreeze_from: int,
    device: torch.device,
) -> float:
    """Asegura que forward_v11_partial + memory_mix_target_nll coincide con Sub1V11MemForCausalLM.forward()."""
    model.eval()
    assert model.corpus_memory is not None
    arr = np.asarray(tok_mm[499_600:499_602], dtype=np.int64)
    full = torch.from_numpy(arr).to(device)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    with torch.no_grad():
        doc_id0 = doc_ids_from_eos(inp, 1)
        raw = model.corpus_memory.extract_raw_bands(inp, doc_id0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            base_logp = Sub1V11ForCausalLM.forward(model, inp).logits.float()
            p_net_y, diag, _, doc_id, _ = forward_v11_partial(model, inp, tgt, raw, unfreeze_from=unfreeze_from)
        base_y = torch.gather(base_logp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        pnet_diff = (base_y - p_net_y.log()).abs().max().item()
        ref_logp = model.corpus_memory.mix_with_network(inp, doc_id, base_logp.exp(), raw).float()
        nll_m_fast, _ = memory_mix_target_nll(model.corpus_memory, inp, tgt, doc_id, p_net_y, diag, raw)
        nll_m_ref = -torch.gather(ref_logp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        max_diff = (nll_m_fast - nll_m_ref).abs().max().item()
        mean_diff = (nll_m_fast - nll_m_ref).abs().mean().item()
    print(
        f"  [Step0Check] max|logp_net|={pnet_diff:.2e} | max|NLL_mix|={max_diff:.2e} | mean|NLL_mix|={mean_diff:.2e}",
        flush=True,
    )
    assert max_diff < 1e-4, f"Divergencia inesperada en Step0Check: {max_diff}"
    return max_diff


def save_merged_base_checkpoint(
    base_ck_dir: Path,
    ema_shadow: dict[str, torch.Tensor],
    out_base_dir: Path,
) -> dict[str, torch.Tensor]:
    """Exporta la red neuronal actualizada (BF16) como checkpoint Sub1V11 estándar y devuelve gate_params."""
    out_base_dir.mkdir(parents=True, exist_ok=True)
    # Partimos del state_dict exacto de base_ck_dir y sustituimos las claves entrenadas con EMA!
    base_model = AutoModelForCausalLM.from_pretrained(
        base_ck_dir, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    sd = base_model.state_dict()
    gate_params: dict[str, torch.Tensor] = {}
    n_updated = 0
    for k, v in ema_shadow.items():
        if k.startswith("corpus_memory."):
            gate_params[k[len("corpus_memory.") :]] = v.detach().cpu().clone()
        else:
            assert k in sd, f"Clave EMA desconocida en base_model: {k}"
            sd[k] = v.detach().cpu().to(sd[k].dtype)
            n_updated += 1
    base_model.load_state_dict(sd, strict=True)
    base_model.save_pretrained(out_base_dir, safe_serialization=True)
    del base_model, sd
    gc.collect()

    for fname in (
        "configuration_v11.py",
        "modeling_v11.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        if (base_ck_dir / fname).exists():
            shutil.copyfile(base_ck_dir / fname, out_base_dir / fname)
    print(f"  [SaveBaseV2] Guardados {n_updated} tensores actualizados + {len(gate_params)} tensores gate en {out_base_dir}", flush=True)
    return gate_params


def main() -> None:
    ap = argparse.ArgumentParser(description="Idea 2: Cooldown conjunto consciente de memoria sobre Sub1-V11 ck_100")
    ap.add_argument("--base-ck", type=Path, required=True)
    ap.add_argument("--init-gate", type=Path, required=True)
    ap.add_argument("--shard-toks", type=Path, required=True)
    ap.add_argument("--shard-lang", type=Path, required=True)
    ap.add_argument("--shard-wiki", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pg-dir", type=Path, required=True)
    ap.add_argument("--start-row", type=int, default=265_000)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--frozen-batch", type=int, default=20)
    ap.add_argument("--microbatch", type=int, default=5)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--unfreeze-from", type=int, default=16)
    ap.add_argument("--mix-weight", type=float, default=0.75)
    ap.add_argument("--lr-backbone", type=float, default=6e-5)
    ap.add_argument("--lr-gate", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--ema-alpha", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--idx-device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--smoke", action="store_true", help="Ejecuta solo 2 pasos + FlopCounterMode + VRAM check")
    ap.add_argument("--skip-final-eval", action="store_true")
    ap.add_argument("--eval-batch", type=int, default=4)
    args = ap.parse_args()

    assert args.batch % args.frozen_batch == 0 and args.frozen_batch % args.microbatch == 0
    end_row = args.start_row + args.steps * args.batch
    assert end_row <= 498_000, f"end_row={end_row} invadiría el rango de validación [498k, 500k)!"

    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(2026)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(12)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = Path.home() / "build_suffix_index"

    # 1. Construir índice out-of-index excluyendo [start_row, end_row) y [498.000, 500.000)
    cd_idx_dir = Path.home() / "v11_idx_cd"
    cd_meta = cd_idx_dir / "meta.json"
    want_meta = {"n_rows": 498_000, "excl_lo": args.start_row, "excl_hi": end_row}
    if not (cd_meta.exists() and json.loads(cd_meta.read_text()) == want_meta and (cd_idx_dir / "sa_idx.i32").exists()):
        if cd_idx_dir.exists():
            shutil.rmtree(cd_idx_dir, ignore_errors=True)
        cd_idx_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Idx] Construyendo Suffix-Trie out-of-index [0, 498000) \\ [{args.start_row}, {end_row})...", flush=True)
        subprocess.run(
            [
                str(bin_path),
                str(args.shard_toks),
                "498000",
                str(cd_idx_dir),
                "48",
                "24",
                str(args.start_row),
                str(end_row),
            ],
            check=True,
        )
        cd_meta.write_text(json.dumps(want_meta), encoding="utf-8")

    # 2. Instanciar modelo Sub1V11MemForCausalLM y cargar ck_100 + gate_ck_100.pt + índice
    corp_len, sa_len, hot_shapes = read_index_shapes(cd_idx_dir)
    base_cfg_dict = json.loads((args.base_ck / "config.json").read_text(encoding="utf-8"))
    for k in ("auto_map", "model_type", "architectures"):
        base_cfg_dict.pop(k, None)
    mem_cfg = Sub1V11MemConfig(
        mem_enabled=True,
        mem_corpus_len=corp_len,
        mem_sa_len=sa_len,
        mem_max_depth=20,
        mem_hot_thresh=48,
        mem_hot_topk=24,
        mem_hot_shapes=hot_shapes,
        mem_gate_hidden=64,
        **base_cfg_dict,
    )

    print(f"[Load] Cargando ck_100 desde {args.base_ck}...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(args.base_ck, trust_remote_code=True, torch_dtype=torch.bfloat16)
    base_sd = base_m.state_dict()
    del base_m
    gc.collect()

    model = Sub1V11MemForCausalLM(mem_cfg)
    missing, unexpected = model.load_state_dict(base_sd, strict=False)
    assert not unexpected and all(k.startswith("corpus_memory.") for k in missing)
    del base_sd
    gc.collect()

    assert model.corpus_memory is not None
    gate_init = torch.load(args.init_gate, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k, v in gate_init.items():
            dict(model.corpus_memory.named_parameters())[k].copy_(v.float())
    load_index_into_module(model.corpus_memory, cd_idx_dir)

    bb_params, gt_params = configure_partial_trainability(model, unfreeze_from=args.unfreeze_from)
    model.to(device)
    if args.idx_device == "cpu":
        move_index_buffers(model.corpus_memory, torch.device("cpu"))

    n_bb = sum(p.numel() for p in bb_params)
    n_gt = sum(p.numel() for p in gt_params)
    print(
        f"[Model] Entrenables: backbone(L{args.unfreeze_from}..19+head+ptr)={n_bb:,} | gate={n_gt:,} | "
        f"idx_dev={args.idx_device} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    tok_mm = np.memmap(args.shard_toks, dtype=np.uint16, mode="r", shape=(500_000, 1001))
    lang_ids = np.fromfile(args.shard_lang, dtype=np.int8)
    is_wiki = np.fromfile(args.shard_wiki, dtype=np.uint8).astype(bool)

    # Pesos de dominio Fase 3 (idénticos a train_v11.py) y pesos de validación BPB 40/20/20/20 x byte + wiki
    rw_p3 = build_row_weights(lang_ids, is_wiki, lang_alpha=0.85, byte_lang_beta=0.70, wiki_boost=2.65)
    rw_router = build_row_weights(lang_ids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.65, wiki_boost=1.0)
    rw_val_bpb = build_row_weights(lang_ids, is_wiki, lang_alpha=1.0, byte_lang_beta=1.0, wiki_boost=2.0)

    # 3. Verificación Step-0 y medición real de FLOPs con FlopCounterMode
    verify_step0_equivalence(model, tok_mm, args.unfreeze_from, device)
    flops_per_row = measure_real_step_flops(model, args.unfreeze_from, device)
    total_cd_rows = args.steps * args.batch
    cd_model_flops = flops_per_row * total_cd_rows
    cd_adam_flops = 6 * (n_bb + n_gt) * args.steps
    cd_total_flops = cd_model_flops + cd_adam_flops
    proj_real = BASE_REAL_FLOPS_V11 + cd_total_flops
    proj_anal = BASE_ANALYTICAL_FLOPS_V11 + cd_total_flops
    print(
        f"[FLOPs FlopCounterMode] {flops_per_row/1e11:.4f}e11 / row | "
        f"cooldown({args.steps}x{args.batch}={total_cd_rows:,} rows) = {cd_total_flops:.4e} | "
        f"TOTAL_REAL={proj_real:.4e} | TOTAL_ANAL={proj_anal:.4e} (limit=3.0000e17)",
        flush=True,
    )
    assert proj_real <= FLOPS_BUDGET and proj_anal <= FLOPS_BUDGET, (
        f"Excede 3.000e17! real={proj_real:.4e} anal={proj_anal:.4e}"
    )

    # 4. Pre-calcular bandas de memoria de validación [499.600, 500.000) una sola vez (0 redundancia)
    val_rows = np.arange(499_600, 500_000, dtype=np.int64)
    val_rw = rw_val_bpb[val_rows]
    if args.smoke:
        val_rows = val_rows[:16]
        val_rw = val_rw[:16]

    print(f"[ValCache] Extrayendo bandas suffix-trie para {len(val_rows)} filas de validación...", flush=True)
    val_bs = min(len(val_rows), 4)
    val_raw_cache: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for s0 in range(0, len(val_rows), val_bs):
            s1 = min(len(val_rows), s0 + val_bs)
            arr = np.asarray(tok_mm[val_rows[s0:s1]], dtype=np.int64)
            inp = torch.from_numpy(arr[:, :-1]).to(device)
            doc_id = doc_ids_from_eos(inp, 1)
            raw = model.corpus_memory.extract_raw_bands(inp, doc_id)
            val_raw_cache.append({k: v.cpu() for k, v in raw.items()})

    # 5. Optimizador AdamW separado (backbone vs gate) + EMA en CPU
    bb_decay = [p for p in bb_params if p.ndim >= 2]
    bb_nodecay = [p for p in bb_params if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": args.lr_backbone, "weight_decay": 0.01},
            {"params": bb_nodecay, "lr": args.lr_backbone, "weight_decay": 0.0},
            {"params": gt_params, "lr": args.lr_gate, "weight_decay": 1e-3},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    ema_shadow: dict[str, torch.Tensor] = {n: p.detach().cpu().clone() for n, p in trainable_named}

    v0_mw, v0_mu, v0_nw = eval_validation(
        model, tok_mm, val_rows, val_rw, args.unfreeze_from, device, val_bs, val_raw_cache
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[Step   0/{args.steps}] VAL bpb_w_mix={v0_mw:.5f} | unw_mix={v0_mu:.5f} | bpb_w_net={v0_nw:.5f} "
        f"(mem_gain={v0_mw - v0_nw:+.5f} nats)",
        flush=True,
    )
    best_val = v0_mw
    best_step = 0
    best_ema: dict[str, torch.Tensor] = {k: v.clone() for k, v in ema_shadow.items()}

    n_run = 2 if args.smoke else args.steps
    n_accum = args.batch // args.microbatch
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, n_run + 1):
        ts = time.time()
        # Warmup + cosine decay -> 0
        if step <= args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_mult = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        opt.param_groups[0]["lr"] = args.lr_backbone * lr_mult
        opt.param_groups[1]["lr"] = args.lr_backbone * lr_mult
        opt.param_groups[2]["lr"] = args.lr_gate * lr_mult

        r_start = args.start_row + (step - 1) * args.batch
        r_end = r_start + args.batch
        row_idx = np.arange(r_start, r_end, dtype=np.int64)
        batch_np = np.asarray(tok_mm[row_idx], dtype=np.int64)
        rw_b = rw_p3[row_idx]
        rrw_b = rw_router[row_idx]

        # Mantener capas congeladas en eval y entrenables en train
        model.eval()
        for l_idx in range(args.unfreeze_from, model.n_eff_layers):
            model.layers[l_idx].train()

        opt.zero_grad(set_to_none=True)
        acc_mix = 0.0
        acc_net = 0.0
        n_fchunks = args.batch // args.frozen_batch
        n_sub = args.frozen_batch // args.microbatch
        ci_global = 0
        for fi in range(n_fchunks):
            flo = fi * args.frozen_batch
            fhi = flo + args.frozen_batch
            full_f = torch.from_numpy(batch_np[flo:fhi]).to(device, non_blocking=True)
            inp_f = full_f[:, :-1]
            tgt_f = full_f[:, 1:]
            rw_f = torch.from_numpy(rw_b[flo:fhi]).to(device, non_blocking=True)
            rrw_f = torch.from_numpy(rrw_b[flo:fhi]).to(device, non_blocking=True)

            doc_id_f = doc_ids_from_eos(inp_f, 1)
            raw_f = model.corpus_memory.extract_raw_bands(inp_f, doc_id_f)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                prefix_f = forward_frozen_prefix(model, inp_f, unfreeze_from=args.unfreeze_from)

            for si in range(n_sub):
                slo = si * args.microbatch
                shi = slo + args.microbatch
                sl = slice(slo, shi)
                inp = inp_f[sl]
                tgt = tgt_f[sl]
                rw_c = rw_f[sl]
                rrw_c = rrw_f[sl]
                raw_sub = {
                    k: (v[:, sl] if k.startswith("band_") else v[sl])
                    for k, v in raw_f.items()
                }
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p_net_y, diag, log_z, doc_id2, bal = forward_trainable_tail(
                        model, inp, tgt, raw_sub, prefix_f, sl=sl,
                        unfreeze_from=args.unfreeze_from,
                        router_row_weights=rrw_c,
                        use_ckpt=args.grad_ckpt,
                    )
                nll_m_tok, nll_n_tok = memory_mix_target_nll(model.corpus_memory, inp, tgt, doc_id2, p_net_y, diag, raw_sub)
                loss_mix = (nll_m_tok.mean(dim=-1) * rw_c).mean()
                loss_net = (nll_n_tok.mean(dim=-1) * rw_c).mean()
                loss = (
                    args.mix_weight * loss_mix
                    + (1.0 - args.mix_weight) * loss_net
                    + 0.005 * bal
                    + 1e-4 * log_z.square().mean()
                ) / float(n_accum)
                loss.backward()
                acc_mix += float(loss_mix.item()) / float(n_accum)
                acc_net += float(loss_net.item()) / float(n_accum)
                ci_global += 1
                if args.smoke and step == 1 and ci_global in (1, 4, 8):
                    print(
                        f"    [mb {ci_global}/{n_accum}] dt={time.time()-ts:.1f}s "
                        f"alloc={torch.cuda.memory_allocated(device)/1e9:.2f}GB "
                        f"peak={torch.cuda.max_memory_allocated(device)/1e9:.2f}GB "
                        f"res={torch.cuda.memory_reserved(device)/1e9:.2f}GB",
                        flush=True,
                    )
            del prefix_f, raw_f, full_f, inp_f, tgt_f

        gnorm = float(torch.nn.utils.clip_grad_norm_(bb_params + gt_params, 1.0).item())
        opt.step()

        # Actualizar sombra EMA en CPU
        a_ema = args.ema_alpha
        with torch.no_grad():
            for n, p in trainable_named:
                ema_shadow[n].mul_(1.0 - a_ema).add_(p.detach().cpu(), alpha=a_ema)

        dt = time.time() - ts
        if step <= 3 or step % 5 == 0 or step == n_run:
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            eta_m = ((n_run - step) * (time.time() - t_start) / step) / 60.0
            print(
                f"  [Step {step:3d}/{n_run}] tr_mix={acc_mix:.5f} tr_net={acc_net:.5f} gnorm={gnorm:.2f} "
                f"lr_bb={opt.param_groups[0]['lr']:.2e} dt={dt:.1f}s peak={peak_gb:.2f}GB eta={eta_m:.1f}m",
                flush=True,
            )

        if (not args.smoke) and (step % args.eval_every == 0 or step == n_run):
            # Evaluar pesos EMA temporalmente
            saved_live = {n: p.detach().cpu().clone() for n, p in trainable_named}
            with torch.no_grad():
                for n, p in trainable_named:
                    p.copy_(ema_shadow[n].to(p.device, dtype=p.dtype))
            vm_w, vm_u, vn_w = eval_validation(
                model, tok_mm, val_rows, val_rw, args.unfreeze_from, device, val_bs, val_raw_cache
            )
            tag = ""
            if vm_w < best_val:
                best_val = vm_w
                best_step = step
                best_ema = {k: v.clone() for k, v in ema_shadow.items()}
                tag = " *BEST*"
            print(
                f"[VAL EMA @{step:3d}] bpb_w_mix={vm_w:.5f} (vs0={vm_w - v0_mw:+.5f}) | "
                f"unw_mix={vm_u:.5f} (vs0={vm_u - v0_mu:+.5f}) | bpb_w_net={vn_w:.5f} (vs0={vn_w - v0_nw:+.5f}){tag}",
                flush=True,
            )
            with torch.no_grad():
                for n, p in trainable_named:
                    p.copy_(saved_live[n].to(p.device, dtype=p.dtype))
            # En el último paso (lr->0), comprobar también los pesos live sin EMA y quedarse el mejor
            if step == n_run:
                lm_w, lm_u, ln_w = eval_validation(
                    model, tok_mm, val_rows, val_rw, args.unfreeze_from, device, val_bs, val_raw_cache
                )
                ltag = ""
                if lm_w < best_val:
                    best_val = lm_w
                    best_step = step
                    best_ema = {k: v.clone() for k, v in saved_live.items()}
                    ltag = " *BEST_LIVE*"
                print(
                    f"[VAL LIVE @{step:3d}] bpb_w_mix={lm_w:.5f} (vs0={lm_w - v0_mw:+.5f}) | "
                    f"unw_mix={lm_u:.5f} (vs0={lm_u - v0_mu:+.5f}) | bpb_w_net={ln_w:.5f} (vs0={ln_w - v0_nw:+.5f}){ltag}",
                    flush=True,
                )
            del saved_live
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.smoke:
        print(
            f"[SMOKE OK] 2 pasos completados | dt_avg={(time.time()-t_start)/2:.1f}s/step | "
            f"peak_vram={torch.cuda.max_memory_allocated(device)/1e9:.2f} GB | "
            f"est_120steps={(120*(time.time()-t_start)/2)/60:.1f}m",
            flush=True,
        )
        return

    # 6. Guardar informe, exportar base_v2 + gate, eliminar índice temporal cd, empacar con índice 500k y evaluar!
    summary = {
        "steps": args.steps,
        "batch": args.batch,
        "start_row": args.start_row,
        "end_row": end_row,
        "unfreeze_from": args.unfreeze_from,
        "flops_per_row_real": flops_per_row,
        "cd_total_flops": cd_total_flops,
        "total_flops_real": proj_real,
        "total_flops_analytical": proj_anal,
        "val0_bpb_w_mix": v0_mw,
        "val0_unw_mix": v0_mu,
        "val0_bpb_w_net": v0_nw,
        "best_step": best_step,
        "best_val_bpb_w_mix": best_val,
        "val_delta_nats": best_val - v0_mw,
    }
    (args.out_dir / "cooldown_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE Cooldown] best_step={best_step} | val_delta={best_val - v0_mw:+.5f} nats", flush=True)

    # Liberar VRAM/RAM y borrar índice cd antes de empaquetar 500k
    del model, opt, val_raw_cache, ema_shadow
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(cd_idx_dir, ignore_errors=True)

    base_v2_dir = args.out_dir / "base_ck_100_v2"
    gate_v2 = save_merged_base_checkpoint(args.base_ck, best_ema, base_v2_dir)
    torch.save(gate_v2, args.out_dir / "gate_ck_100_v2.pt")
    del best_ema
    gc.collect()

    if args.skip_final_eval or best_step == 0:
        if best_step == 0:
            print("[SKIP EVAL] best_step=0 (sin mejora en validación sobre Opción A 0,9439)", flush=True)
        return

    # Construir índice completo 500.000 filas (si no existe ya)
    full_idx_dir = Path.home() / "v11_idx_full500"
    if not (full_idx_dir / "sa_idx.i32").exists():
        full_idx_dir.mkdir(parents=True, exist_ok=True)
        print("[FullIdx] Construyendo índice completo 500.000 filas para ck_100_v2...", flush=True)
        subprocess.run(
            [str(bin_path), str(args.shard_toks), "500000", str(full_idx_dir), "48", "24"],
            check=True,
        )

    packed_v2 = args.out_dir / "ck_100_v2"
    pack_hf_checkpoint(base_v2_dir, full_idx_dir, gate_v2, packed_v2)
    shutil.rmtree(full_idx_dir, ignore_errors=True)

    eval_v2_dir = args.out_dir / "eval_ck_100_v2"
    run_lm_eval(packed_v2, eval_v2_dir, args.pg_dir, batch_size=args.eval_batch)


if __name__ == "__main__":
    main()
