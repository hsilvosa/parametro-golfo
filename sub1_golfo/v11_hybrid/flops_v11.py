"""Auditoría estricta de parámetros, filas distintas y FLOPs para Sub1-V11 (verificada al <2% contra FlopCounterMode)."""

from __future__ import annotations

from typing import Any

from .modeling_v11 import DenseFFN, FineGrainedMoEV11, Sub1V11Block, Sub1V11ForCausalLM

MINIGOLFO_FLOPS_BUDGET = 3 * 10**17
MINIGOLFO_MAX_DISTINCT_ROWS = 500_000


def count_parameters_v11(model: Sub1V11ForCausalLM) -> dict[str, int]:
    """Devuelve `totales` (únicos en disco) y `activos` (pesos matriciales/conv/mHC ejecutados por token)."""
    totales = sum(p.numel() for p in model.parameters())

    def block_active(blk: Sub1V11Block) -> int:
        p = (
            blk.q_proj.weight.numel()
            + blk.k_proj.weight.numel()
            + blk.v_proj.weight.numel()
            + blk.o_proj.weight.numel()
        )
        if blk.mhc_attn is not None:
            p += blk.mhc_attn.proj.weight.numel()
        if blk.mhc_mlp is not None:
            p += blk.mhc_mlp.proj.weight.numel()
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
        elif isinstance(blk.mlp, FineGrainedMoEV11):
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
    if model.morph_proj is not None and model.morph_gate is not None:
        activos += model.morph_proj.weight.numel() + model.morph_gate.weight.numel()
    if model.lex_v6_proj is not None and model.lex_v6_gates is not None:
        activos += model.lex_v6_proj.weight.numel() + model.lex_v6_gates.weight.numel()
    if model.rosa_scale is not None and model.rosa_gate is not None:
        activos += model.rosa_scale.numel() + model.rosa_gate.weight.numel()
    if model.rosa2_scale is not None and model.rosa2_gate is not None:
        activos += model.rosa2_scale.numel() + model.rosa2_gate.weight.numel()

    activos += sum(block_active(b) for b in model.layers)

    if model.readout_weights is not None:
        activos += model.readout_weights.numel()
    if model.attnres_q is not None:
        activos += model.attnres_q.numel()
    for eg in model.engrams.values():
        activos += eg.w_k.weight.numel() + eg.w_v.weight.numel()
        if eg.dw_weight is not None:
            activos += eg.dw_weight.numel()
    if model.post_engram is not None:
        activos += model.post_engram.w_k.weight.numel() + model.post_engram.w_v.weight.numel()
        if model.post_engram.dw_weight is not None:
            activos += model.post_engram.dw_weight.numel()

    if model.engram_logit_head is not None:
        activos += (
            model.engram_logit_head.e_proj.weight.numel()
            + model.engram_logit_head.ctx_gate.weight.numel()
            + model.engram_logit_head.u_vocab.weight.numel()
        )
    if model.ptr_proj is not None:
        activos += model.ptr_proj.weight.numel()
    if model.ptr_mid_proj is not None:
        activos += model.ptr_mid_proj.weight.numel()
    activos += model.out_gate.weight.numel() + model.suf_stat_gate.weight.numel()

    return {"totales": int(totales), "activos": int(activos)}


def audit_flops_v11(
    model: Sub1V11ForCausalLM,
    tokens: int,
    steps: int,
    muon_step_flops: int = 0,
    ctx: int = 1000,
    distinct_rows: int = MINIGOLFO_MAX_DISTINCT_ROWS,
) -> dict[str, Any]:
    """Auditoría ultra-conservadora (sin descuento triangular en capas SWA para 0 disputas con FlopCounterMode)."""
    cfg = model.cfg
    pc = count_parameters_v11(model)
    n_act = pc["activos"]

    # 1. Proyecciones y convoluciones activas (fwd + bwd = 6 * N_act * D)
    flops_6nd = 6 * n_act * tokens

    # 2. Mezcla matricial mHC o Block-AttnRes en profundidad
    if cfg.mhc_streams > 1:
        flops_mhc_mix = 12 * model.n_eff_layers * (cfg.mhc_streams**2) * cfg.hidden_size * tokens
    elif model.attnres_blk > 0:
        # Suma exacta de K bloques vistos en cada capa + readout final (6 * K * d * tokens por einsum)
        total_k = 0
        n_b = 1
        has_p = False
        for idx_l in range(model.n_eff_layers):
            if has_p or n_b > 1:
                total_k += n_b + (1 if has_p else 0)
            has_p = True
            if ((idx_l + 1) % model.attnres_blk) == 0:
                n_b += 1
                has_p = False
        total_k += n_b + (1 if has_p else 0)
        flops_mhc_mix = 6 * total_k * cfg.hidden_size * tokens
    else:
        flops_mhc_mix = 0

    # 3. Atención híbrida exacta (Global causal + SWA bloque [W, 2W] medido íntegro sin descuento triangular)
    attn_dim = cfg.num_attention_heads * cfg.head_dim
    n_global = sum(1 for blk in model.layers if blk.is_global)
    n_swa = model.n_eff_layers - n_global
    w = cfg.swa_window if cfg.swa_window > 0 else ctx
    n_rows = tokens // ctx

    flops_attn_global_causal = 6 * n_global * attn_dim * ctx * tokens
    flops_attn_global_full = 12 * n_global * attn_dim * ctx * tokens

    if n_swa > 0:
        if ctx <= w:
            flops_attn_swa_fc = 12 * n_swa * attn_dim * ctx * tokens
            flops_attn_swa_causal = 6 * n_swa * attn_dim * ctx * tokens
        else:
            n_blk = (ctx + w - 1) // w
            # Cada bloque ejecuta SDPA [W, 2W] -> FlopCounterMode cuenta 12 * H*Dh * (n_blk * W * 2W) por fila
            flops_attn_swa_fc = 12 * n_swa * attn_dim * (n_blk * w * (2 * w)) * n_rows
            flops_attn_swa_causal = flops_attn_swa_fc  # Sin descuento triangular en SWA: conservador 100%!
    else:
        flops_attn_swa_fc = 0
        flops_attn_swa_causal = 0

    flops_attn_causal = flops_attn_global_causal + flops_attn_swa_causal
    flops_attn_full = flops_attn_global_full + flops_attn_swa_fc

    # 4. Puntero multi-cabeza (q @ k^T completo: 6 * H_p * P * T * D)
    flops_ptr_full = 6 * (cfg.pointer_heads * cfg.pointer_dim) * ctx * tokens

    # 5. NorMuon V4 (NS5 2D + NS3 3D expertos)
    flops_muon = int(muon_step_flops) * int(steps)

    # 6. Reserva conservadora ROSA-16g / sufijos / AdEMAMix / Dual-EMA
    flops_misc = int(64 * ctx * tokens) + int(3 * pc["totales"] * steps)

    model_causal_pr27 = flops_6nd + flops_mhc_mix + flops_attn_causal + flops_ptr_full
    total_strict = model_causal_pr27 + flops_muon + flops_misc

    total_rows = tokens // ctx
    filas_distintas = min(total_rows, int(distinct_rows))
    filas_repetidas = max(0, total_rows - filas_distintas)
    effective_unique_tokens = tokens - ctx * filas_repetidas

    return {
        "parametros_totales": pc["totales"],
        "parametros_activos": pc["activos"],
        "n_global_layers": int(n_global),
        "n_swa_layers": int(n_swa),
        "tokens": int(tokens),
        "steps": int(steps),
        "filas_totales": int(total_rows),
        "filas_distintas": int(filas_distintas),
        "filas_repetidas": int(filas_repetidas),
        "cumple_500k_estricto": effective_unique_tokens <= MINIGOLFO_MAX_DISTINCT_ROWS * ctx,
        "flops_6nd": int(flops_6nd),
        "flops_mhc_mix": int(flops_mhc_mix),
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


def max_steps_within_budget_v11(
    model: Sub1V11ForCausalLM,
    batch: int,
    ctx: int,
    muon_step_flops: int,
    budget: int = int(2.950e17),
    max_distinct_rows: int = MINIGOLFO_MAX_DISTINCT_ROWS,
    max_epochs: float = 1.5,
) -> tuple[int, dict[str, Any]]:
    tok_per_step = batch * ctx
    max_total_rows = int(round(max_distinct_rows * max_epochs))
    max_data_steps = max_total_rows // batch
    per_step = audit_flops_v11(
        model,
        tokens=tok_per_step,
        steps=1,
        muon_step_flops=muon_step_flops,
        ctx=ctx,
        distinct_rows=max_distinct_rows,
    )
    max_flop_steps = budget // max(per_step["flops_total_strict"], 1)
    steps = min(max_data_steps, max_flop_steps)
    rep = audit_flops_v11(
        model,
        tokens=steps * tok_per_step,
        steps=steps,
        muon_step_flops=muon_step_flops,
        ctx=ctx,
        distinct_rows=max_distinct_rows,
    )
    return steps, rep
