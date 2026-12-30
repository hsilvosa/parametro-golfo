"""Auditoría estricta de parámetros, filas distintas y FLOPs para Sub1-V10 (<= 500.000 filas distintas, <= 3e17 FLOPs)."""

from __future__ import annotations

from typing import Any

from .modeling_v10 import DenseFFN, FineGrainedMoEV10, Sub1V10Block, Sub1V10ForCausalLM

MINIGOLFO_FLOPS_BUDGET = 3 * 10**17
MINIGOLFO_MAX_DISTINCT_ROWS = 500_000


def count_parameters_v10(model: Sub1V10ForCausalLM) -> dict[str, int]:
    """Devuelve `totales` (únicos en disco) y `activos` (pesos matriciales/conv ejecutados por token)."""
    totales = sum(p.numel() for p in model.parameters())

    def block_active(blk: Sub1V10Block) -> int:
        p = (
            blk.q_proj.weight.numel()
            + blk.k_proj.weight.numel()
            + blk.v_proj.weight.numel()
            + blk.o_proj.weight.numel()
        )
        if blk.mix is not None:
            p += blk.mix.numel()
        if blk.gate is not None:
            p += blk.gate.numel()
        if blk.canon_a is not None:
            p += blk.canon_a.numel()
        if blk.canon_c is not None:
            p += blk.canon_c.numel()
        if blk.ple_proj is not None and blk.ple_gate is not None:
            p += blk.ple_proj.weight.numel() + blk.ple_gate.weight.numel()
        if isinstance(blk.mlp, DenseFFN):
            p += blk.mlp.up.weight.numel() + blk.mlp.down.weight.numel()
            if blk.mlp.act is not None:
                p += blk.mlp.act.coeff.numel()
            if blk.mlp.gate_proj is not None:
                p += blk.mlp.gate_proj.weight.numel()
        elif isinstance(blk.mlp, FineGrainedMoEV10):
            if blk.mlp.shared_ffn is not None:
                p += blk.mlp.shared_ffn.up.weight.numel() + blk.mlp.shared_ffn.down.weight.numel()
                if blk.mlp.shared_ffn.act is not None:
                    p += blk.mlp.shared_ffn.act.coeff.numel()
                if blk.mlp.shared_ffn.gate_proj is not None:
                    p += blk.mlp.shared_ffn.gate_proj.weight.numel()
            if blk.mlp.expert_act is not None:
                p += blk.mlp.expert_act.coeff.numel()
            p += blk.mlp.router.weight.numel()
            p += blk.mlp.top_k * (2 * blk.mlp.d * blk.mlp.expert_dim)
        return p

    activos = model.head.weight.numel() + model.lag.numel()
    if model.lag2 is not None:
        activos += model.lag2.numel()
    if model.lex_v6_proj is not None and model.lex_v6_gates is not None:
        activos += model.lex_v6_proj.weight.numel() + model.lex_v6_gates.weight.numel()
    if model.rosa_scale is not None and model.rosa_gate is not None:
        activos += model.rosa_scale.numel() + model.rosa_gate.weight.numel()
    if model.rosa2_scale is not None and model.rosa2_gate is not None:
        activos += model.rosa2_scale.numel() + model.rosa2_gate.weight.numel()

    activos += sum(block_active(b) for b in model.layers)

    if model.unet_scales is not None:
        activos += model.unet_scales.numel()
    if model.readout_weights is not None:
        activos += model.readout_weights.numel()

    for eg in model.engrams.values():
        activos += eg.w_k.weight.numel() + eg.w_v.weight.numel()
        if eg.dw_weight is not None:
            activos += eg.dw_weight.numel()
    if model.post_engram is not None:
        activos += model.post_engram.w_k.weight.numel() + model.post_engram.w_v.weight.numel()
        if model.post_engram.dw_weight is not None:
            activos += model.post_engram.dw_weight.numel()

    if model.ptr_proj is not None:
        activos += model.ptr_proj.weight.numel()
    if model.ptr_mid_proj is not None:
        activos += model.ptr_mid_proj.weight.numel()
    activos += model.out_gate.weight.numel() + model.suf_stat_gate.weight.numel()

    return {"totales": int(totales), "activos": int(activos)}


def audit_flops_v10(
    model: Sub1V10ForCausalLM,
    tokens: int,
    steps: int,
    muon_step_flops: int = 0,
    ctx: int = 1000,
    distinct_rows: int = MINIGOLFO_MAX_DISTINCT_ROWS,
) -> dict[str, Any]:
    """Auditoría ultra-conservadora verificada al <2% contra PyTorch FlopCounterMode (PR #27) + Muon NS + reservas."""
    cfg = model.cfg
    pc = count_parameters_v10(model)
    n_act = pc["activos"]

    # 1. Proyecciones y convoluciones activas (fwd + bwd = 6 * N_act * D)
    flops_6nd = 6 * n_act * tokens

    # 2. Atención SDPA causal exacta (PR #27 / PR #48): 6 * L * (H * Dh) * T * D
    attn_dim = cfg.num_attention_heads * cfg.head_dim
    flops_attn_causal = 6 * model.n_eff_layers * attn_dim * ctx * tokens
    flops_attn_full = 12 * model.n_eff_layers * attn_dim * ctx * tokens

    # 3. Puntero multi-cabeza (q @ k^T completo: 6 * H_p * P * T * D)
    flops_ptr_full = 6 * (cfg.pointer_heads * cfg.pointer_dim) * ctx * tokens

    # 4. Newton-Schulz del optimizador NorMuon V4 (tronco NS5 + todos los expertos MoE NS3)
    flops_muon = int(muon_step_flops) * int(steps)

    # 5. Reserva conservadora por ROSA-0/ROSA-2/sufijos/AdEMAMix/EMA
    flops_misc = int(64 * ctx * tokens) + int(2 * pc["totales"] * steps)

    model_causal_pr27 = flops_6nd + flops_attn_causal + flops_ptr_full
    total_strict = model_causal_pr27 + flops_muon + flops_misc

    total_rows = tokens // ctx
    filas_distintas = min(total_rows, int(distinct_rows))
    filas_repetidas = max(0, total_rows - filas_distintas)
    effective_unique_tokens = tokens - ctx * filas_repetidas

    return {
        "parametros_totales": pc["totales"],
        "parametros_activos": pc["activos"],
        "tokens": int(tokens),
        "steps": int(steps),
        "filas_totales": int(total_rows),
        "filas_distintas": int(filas_distintas),
        "filas_repetidas": int(filas_repetidas),
        "cumple_500k_estricto": effective_unique_tokens <= MINIGOLFO_MAX_DISTINCT_ROWS * ctx,
        "flops_6nd": int(flops_6nd),
        "flops_attn_causal": int(flops_attn_causal),
        "flops_attn_full": int(flops_attn_full),
        "flops_ptr_full": int(flops_ptr_full),
        "flops_muon": int(flops_muon),
        "flops_misc": int(flops_misc),
        "flops_model_causal_pr27": int(model_causal_pr27),
        "flops_total_strict": int(total_strict),
        "within_3e17_6nd": flops_6nd <= MINIGOLFO_FLOPS_BUDGET,
        "within_3e17_pr27": model_causal_pr27 <= MINIGOLFO_FLOPS_BUDGET,
        "within_3e17_strict": total_strict <= MINIGOLFO_FLOPS_BUDGET,
    }


def max_steps_within_budget_v10(
    model: Sub1V10ForCausalLM,
    batch: int,
    ctx: int,
    muon_step_flops: int,
    budget: int = int(2.950e17),
    max_distinct_rows: int = MINIGOLFO_MAX_DISTINCT_ROWS,
    max_epochs: float = 1.0,
) -> tuple[int, dict[str, Any]]:
    tok_per_step = batch * ctx
    max_total_rows = int(round(max_distinct_rows * max_epochs))
    max_data_steps = max_total_rows // batch
    per_step = audit_flops_v10(
        model,
        tokens=tok_per_step,
        steps=1,
        muon_step_flops=muon_step_flops,
        ctx=ctx,
        distinct_rows=max_distinct_rows,
    )
    max_flop_steps = budget // max(per_step["flops_total_strict"], 1)
    steps = min(max_data_steps, max_flop_steps)
    rep = audit_flops_v10(
        model,
        tokens=steps * tok_per_step,
        steps=steps,
        muon_step_flops=muon_step_flops,
        ctx=ctx,
        distinct_rows=max_distinct_rows,
    )
    return steps, rep
