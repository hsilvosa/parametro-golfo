"""Auditoría estricta de parámetros y FLOPs para Sub1-V8 (verificada contra FlopCounterMode + Muon NS)."""

from __future__ import annotations

from typing import Any

from .modeling_v8 import DenseFFN, FineGrainedMoEV8, Sub1V8Block, Sub1V8ForCausalLM

MINIGOLFO_FLOPS_BUDGET = 3 * 10**17


def count_parameters_v8(model: Sub1V8ForCausalLM) -> dict[str, int]:
    """Devuelve `totales` (únicos en disco) y `activos` (pesos matriciales/conv ejecutados por token)."""
    totales = sum(p.numel() for p in model.parameters())

    def block_active(blk: Sub1V8Block) -> int:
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
        elif isinstance(blk.mlp, FineGrainedMoEV8):
            if blk.mlp.shared_ffn is not None:
                p += blk.mlp.shared_ffn.up.weight.numel() + blk.mlp.shared_ffn.down.weight.numel()
                if blk.mlp.shared_ffn.act is not None:
                    p += blk.mlp.shared_ffn.act.coeff.numel()
            if blk.mlp.expert_act is not None:
                p += blk.mlp.expert_act.coeff.numel()
            p += blk.mlp.router.weight.numel()
            p += blk.mlp.top_k * (2 * blk.mlp.d * blk.mlp.expert_dim)
        return p

    activos = model.head.weight.numel() + model.lag.numel()
    if model.lag2 is not None:
        activos += model.lag2.numel()
    if model.lex_v3_proj is not None and model.lex_v3_gates is not None:
        activos += model.lex_v3_proj.weight.numel() + model.lex_v3_gates.weight.numel()
    if model.rosa_scale is not None and model.rosa_gate is not None:
        activos += model.rosa_scale.numel() + model.rosa_gate.weight.numel()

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


def audit_flops_v8(
    model: Sub1V8ForCausalLM,
    tokens: int,
    steps: int,
    muon_step_flops: int = 0,
    ctx: int = 1000,
) -> dict[str, Any]:
    """Auditoría ultra-conservadora verificada al <1% con PyTorch FlopCounterMode (PR #27) + Muon NS + reservas."""
    cfg = model.cfg
    pc = count_parameters_v8(model)
    n_act = pc["activos"]

    # 1. Proyecciones y convoluciones activas (fwd + bwd = 6 * N_act * D)
    flops_6nd = 6 * n_act * tokens

    # 2. Atención SDPA causal exacta (PR #27 / PR #48): 6 * L * (H * Dh) * T * D
    #    (completa no causal = 12 * L * d * T * D)
    attn_dim = cfg.num_attention_heads * cfg.head_dim
    flops_attn_causal = 6 * model.n_eff_layers * attn_dim * ctx * tokens
    flops_attn_full = 12 * model.n_eff_layers * attn_dim * ctx * tokens

    # 3. Puntero multi-cabeza + mezcla einsum (q @ k^T completo + mezcla de ramas = 6 * (H_p*(P+1) + S) * T * D)
    n_suf = 6 if cfg.canon_suffix_branch else 5
    flops_ptr_full = (
        6 * (cfg.pointer_heads * (cfg.pointer_dim + 1) + n_suf) * ctx * tokens
    )

    # 4. Newton-Schulz del optimizador NorMuon V4 (tronco NS5 + todos los expertos MoE NS3)
    flops_muon = int(muon_step_flops) * int(steps)

    # 5. Reserva conservadora por ROSA/índices/EMA (~1e14 en 1B tokens, estilo PR #111/#116)
    flops_misc = int(64 * ctx * tokens) + int(2 * pc["totales"] * steps)

    model_causal_pr27 = flops_6nd + flops_attn_causal + flops_ptr_full
    total_strict = model_causal_pr27 + flops_muon + flops_misc

    return {
        "parametros_totales": pc["totales"],
        "parametros_activos": pc["activos"],
        "tokens": int(tokens),
        "steps": int(steps),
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


def max_steps_within_budget_v8(
    model: Sub1V8ForCausalLM,
    batch: int,
    ctx: int,
    muon_step_flops: int,
    budget: int = MINIGOLFO_FLOPS_BUDGET,
    max_tokens: int = 2_000_000_000,
) -> tuple[int, dict[str, Any]]:
    tok_per_step = batch * ctx
    max_data_steps = max_tokens // tok_per_step
    per_step = audit_flops_v8(model, tokens=tok_per_step, steps=1, muon_step_flops=muon_step_flops, ctx=ctx)
    max_flop_steps = budget // max(per_step["flops_total_strict"], 1)
    steps = min(max_data_steps, max_flop_steps)
    rep = audit_flops_v8(model, tokens=steps * tok_per_step, steps=steps, muon_step_flops=muon_step_flops, ctx=ctx)
    return steps, rep
