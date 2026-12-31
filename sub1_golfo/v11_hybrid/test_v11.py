"""Suite de pruebas estrictas para Sub1-V11: SWA por bloques bit-exacto, causalidad FP32 (cruzando ventana W), mHC, Engram-to-Logits, Inducción j+1, HF y FlopCounterMode."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sub1_golfo.v11_hybrid.configuration_v11 import Sub1V11Config
from sub1_golfo.v11_hybrid.flops_v11 import (
    MINIGOLFO_FLOPS_BUDGET,
    MINIGOLFO_MAX_DISTINCT_ROWS,
    audit_flops_v11,
    max_steps_within_budget_v11,
)
from sub1_golfo.v11_hybrid.modeling_v11 import Sub1V11ForCausalLM, block_chunked_swa_sdpa, doc_ids_from_eos
from sub1_golfo.v11_hybrid.optim_v11 import DualWeightEMA, NorMuonV4V11Optimizer
from sub1_golfo.v11_hybrid.train_v11 import build_lex_maps_utf8, ensure_tokenizer, preset_config_v11, save_v11_hf


def _small_v11_cfg() -> Sub1V11Config:
    return Sub1V11Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_window=16,
        global_attn_layers=[1, 3],
        max_position_embeddings=96,
        mhc_streams=4,
        mhc_sinkhorn_iters=5,
        xsa=True,
        head_gate=True,
        intra_doc_mask=True,
        value_residual=True,
        readout_skip=True,
        canon_conv_kernel=4,
        ffn_act="splinekan",
        num_experts=8,
        experts_per_token=2,
        moe_expert_dim=32,
        moe_shared_dim=32,
        moe_shared_gated=True,
        moe_layers=[0, 1, 2, 3],
        moe_aux_weight=0.0,
        lag2=True,
        lex_v6_tables=10,
        lex_v6_buckets=256,
        lex_v6_dim=12,
        morph_dim=12,
        rosa_layer0=True,
        rosa_mid_layer=2,
        engram_enabled=True,
        engram_layers=[1, 3],
        engram_post_backbone=True,
        engram_dim=8,
        engram_buckets_2g=251,
        engram_buckets_3g=241,
        engram_buckets_4g=239,
        engram_buckets_skip=233,
        engram_raw_2g=229,
        engram_raw_3g=227,
        engram_conv_kernel=4,
        ple_dim=16,
        engram_logit_dim=16,
        engram_logit_buckets=256,
        engram_logit_table_dim=8,
        pointer_heads=4,
        pointer_dim=16,
        pointer_dist_buckets=16,
        pointer_null_key=True,
        pointer_mid_layer=1,
        pointer_induction_head=True,
        canon_suffix_branch=True,
        z_loss_weight=0.0,
        logit_calib=True,
    )


def test_block_chunked_swa_exact() -> None:
    """Comprueba equivalencia bit-exacta entre block_chunked_swa_sdpa y atención densa con máscara SWA-W + <eos>."""
    torch.manual_seed(99)
    b, h, t, dh, w = 2, 4, 55, 16, 16  # T=55 no es múltiplo de W=16!
    q = torch.randn(b, h, t, dh)
    k = torch.randn(b, h, t, dh)
    v = torch.randn(b, h, t, dh)
    ids = torch.randint(2, 100, (b, t))
    ids[:, 0] = 1
    ids[:, 20] = 1
    ids[1, 39] = 1
    doc_id = doc_ids_from_eos(ids, 1)
    pad_keep = torch.ones((b, t), dtype=torch.bool)
    pad_keep[1, 45:] = False

    pos = torch.arange(t)
    dist = pos[:, None] - pos[None, :]
    dense_m = (dist >= 0) & (dist < w)
    dense_m = dense_m[None, :, :] & (doc_id[:, :, None] == doc_id[:, None, :]) & pad_keep[:, None, :]
    all_f = ~dense_m.any(dim=-1, keepdim=True)
    dense_m = dense_m | (all_f & torch.eye(t, dtype=torch.bool).unsqueeze(0))

    out_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_m.unsqueeze(1), is_causal=False)
    out_blk = block_chunked_swa_sdpa(q, k, v, doc_id=doc_id, window=w, pad_keep=pad_keep)
    # Solo comparamos posiciones no-padding (las de padding nunca son consultadas por tokens válidos)
    diff0 = (out_ref[0] - out_blk[0]).abs().max().item()
    diff1 = (out_ref[1, :, :45] - out_blk[1, :, :45]).abs().max().item()
    assert max(diff0, diff1) < 1e-5, f"SWA block mismatch: {diff0}, {diff1}"
    print(f"[V11 block_chunked_swa bit-exact T=55 W=16] diff0={diff0:.2e} diff1={diff1:.2e} OK")


def test_causality_parity_and_eos() -> None:
    torch.manual_seed(17)
    cfg = _small_v11_cfg()
    m = Sub1V11ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.05)

    # Longitud 57 > swa_window=16 para cruzar múltiples fronteras de bloque SWA!
    x = torch.randint(2, 256, (2, 58))
    x[:, 0] = 1
    x[:, 26] = 1
    x[0, 14:21] = x[0, 3:10]
    x[0, 36:44] = x[0, 27:35]
    x[1, 18:24] = x[1, 4:10]

    inp, tgt = x[:, :-1], x[:, 1:]
    with torch.no_grad():
        out_full = m(inp).logits
        lse_err = torch.logsumexp(out_full.float(), dim=-1).abs().max().item()
        assert lse_err < 1e-4, f"logsumexp != 0: {lse_err}"

        loss_fast = m.objective(inp, tgt).item()
        loss_ref = F.nll_loss(out_full.flatten(0, 1), tgt.flatten()).item()
        obj_diff = abs(loss_fast - loss_ref)
        assert obj_diff < 1e-4, f"Desajuste objective vs forward: {obj_diff}"

        # Comprobamos prefijos antes, justo en, y después de swa_window=16 y frontera <eos>=26!
        max_prefix_diff = 0.0
        for t in (0, 1, 2, 15, 16, 17, 25, 26, 27, 32, 42, 56):
            pref = m(inp[:, : t + 1]).logits[:, -1, :]
            d = (out_full[:, t, :] - pref).abs().max().item()
            max_prefix_diff = max(max_prefix_diff, d)
        assert max_prefix_diff < 1e-4, f"Fuga causal detectada: {max_prefix_diff}"

        inp2 = inp.clone()
        inp2[:, 1:26] = torch.randint(2, 256, (2, 25))
        out2 = m(inp2).logits
        doc_leak = (out_full[:, 26:, :] - out2[:, 26:, :]).abs().max().item()
        assert doc_leak < 1e-4, f"Fuga entre documentos separados por <eos>: {doc_leak}"

        perm = torch.randperm(254)[:40] + 2
        inp_u = torch.cat([torch.tensor([1]), perm[:-1]]).unsqueeze(0)
        tgt_u = perm.unsqueeze(0)
        nll_u = m.objective(inp_u, tgt_u).item()
        assert nll_u > math.log(256) - 0.5, f"NLL sospechoso: {nll_u}"

    print(
        f"[V11 causality+SWA+mHC+EngramLogit+IndHead+eos] lse={lse_err:.2e} obj_diff={obj_diff:.2e} "
        f"prefix_diff={max_prefix_diff:.2e} doc_leak={doc_leak:.2e} OK"
    )


def test_hf_export_and_optimizer(tok_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _small_v11_cfg()
    cfg.vocab_size = 16384
    cfg.moe_aux_weight = 0.005
    cfg.z_loss_weight = 1e-4
    m = Sub1V11ForCausalLM(cfg)
    maps = build_lex_maps_utf8(tok_path)
    m.set_lex_maps(*maps)

    opt = NorMuonV4V11Optimizer(m, batch=4, ademamix_t_warmup=5)
    ema = DualWeightEMA(m, slow_alpha=0.1, fast_alpha=0.2)

    for step in range(3):
        x = torch.randint(2, 16384, (2, 37))
        x[:, 0] = 1
        rw = torch.tensor([0.8, 1.2], dtype=torch.float32)
        rrw = torch.tensor([0.6, 1.4], dtype=torch.float32)
        opt.zero_grad()
        loss = m.objective(
            x[:, :-1], x[:, 1:],
            row_weights=rw, router_row_weights=rrw, global_rw_norm=True,
            z_loss_scale=torch.tensor(0.5),
            lex_drop_p=torch.tensor(0.1),
            resid_drop_p=torch.tensor(0.03),
        )
        loss.backward()
        opt.step(step, 10)
        m.update_moe_biases()
        ema.update(m, step + 1)

    opt.load_state_dict(opt.state_dict())
    ema.load_state_dict(ema.state_dict())

    m.eval()
    x_eval = torch.randint(2, 16384, (2, 36))
    x_eval[:, 0] = 1
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ck_100"
        save_v11_hf(m, out, tok_path, state_dict_override=ema.export_state_dict(m, "slow"))
        hf = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
        assert "--" not in str(hf.config.auto_map)

        m_ref = Sub1V11ForCausalLM(cfg).eval()
        m_ref.load_state_dict(ema.export_state_dict(m, "slow"), strict=True)
        m_ref.to(torch.bfloat16)
        hf.to(torch.bfloat16)
        with torch.no_grad():
            y_ref = m_ref(x_eval).logits
            y_hf = hf(x_eval).logits
            mask = torch.ones_like(x_eval)
            mask[1, 20:] = 0
            y_pad = hf(x_eval, attention_mask=mask).logits
            pad_diff = (y_pad[0] - y_hf[0]).abs().max().item()
            assert pad_diff < 1e-4, f"Padding afectó fila 0: {pad_diff}"
        diff = (y_ref - y_hf).abs().max().item()
        assert diff < 1e-4, f"Paridad HF falló: {diff}"
        print(f"[V11 hf export + NorMuonV4+SafeAdEMAMix + DualEMA] diff={diff:.2e} pad_diff={pad_diff:.2e} OK")


def test_flop_counter_parity() -> None:
    """Comprueba que audit_flops_v11 coincide con FlopCounterMode (SDPBackend.MATH) a ctx=128 > swa_window=16."""
    torch.manual_seed(7)
    cfg = _small_v11_cfg()
    cfg.max_position_embeddings = 128
    cfg.canon_conv_kernel = 0
    cfg.engram_conv_kernel = 0
    m = Sub1V11ForCausalLM(cfg)
    x = torch.randint(2, cfg.vocab_size, (1, 129))
    x[:, 0] = 1

    with FlopCounterMode(display=False) as fc:
        with sdpa_kernel(SDPBackend.MATH):
            loss = m.objective(x[:, :-1], x[:, 1:])
        loss.backward()

    fc_full = fc.get_total_flops()
    rep = audit_flops_v11(m, tokens=128, steps=1, muon_step_flops=0, ctx=128)
    anal_full = rep["flops_6nd"] + rep["flops_mhc_mix"] + rep["flops_attn_full"] + rep["flops_ptr_full"]
    ratio = anal_full / max(fc_full, 1)
    assert 0.995 <= ratio <= 1.05, f"Desajuste FlopCounterMode: fc={fc_full:,} vs anal={anal_full:,} (ratio={ratio:.4f})"
    print(f"[V11 FlopCounterMode parity SWA+mHC+EngramLogit ctx=128] fc_full={fc_full:,} | anal_full={anal_full:,} | ratio={ratio:.4f} OK")

    # También validar Block-AttnRes (mhc_streams=1, attnres_block_size=2) contra FlopCounterMode + causalidad!
    cfg_ar = _small_v11_cfg()
    cfg_ar.max_position_embeddings = 128
    cfg_ar.mhc_streams = 1
    cfg_ar.attnres_block_size = 2
    cfg_ar.canon_conv_kernel = 0
    cfg_ar.engram_conv_kernel = 0
    m_ar = Sub1V11ForCausalLM(cfg_ar)
    with torch.no_grad():
        m_ar.attnres_q.normal_(0.0, 0.2)
    with FlopCounterMode(display=False) as fc_ar:
        with sdpa_kernel(SDPBackend.MATH):
            loss_ar = m_ar.objective(x[:, :-1], x[:, 1:])
        loss_ar.backward()
    fc_ar_full = fc_ar.get_total_flops()
    rep_ar = audit_flops_v11(m_ar, tokens=128, steps=1, muon_step_flops=0, ctx=128)
    anal_ar = rep_ar["flops_6nd"] + rep_ar["flops_mhc_mix"] + rep_ar["flops_attn_full"] + rep_ar["flops_ptr_full"]
    ratio_ar = anal_ar / max(fc_ar_full, 1)
    assert 0.995 <= ratio_ar <= 1.03, f"Desajuste FlopCounterMode AttnRes: fc={fc_ar_full:,} vs anal={anal_ar:,} (ratio={ratio_ar:.4f})"
    # Causalidad estricta en Block-AttnRes
    m_ar.eval()
    with torch.no_grad():
        y_ar = m_ar(x[:, :-1]).logits
        p_ar = m_ar(x[:, :33]).logits[:, -1, :]
        ar_diff = (y_ar[:, 32, :] - p_ar).abs().max().item()
        assert ar_diff < 1e-4, f"Fuga causal AttnRes: {ar_diff}"
    print(f"[V11 FlopCounterMode+causality Block-AttnRes ctx=128] fc_full={fc_ar_full:,} | anal_full={anal_ar:,} | ratio={ratio_ar:.4f} | diff={ar_diff:.2e} OK")


def test_presets_budget() -> None:
    specs = [
        ("V11_attnres_21L_d512", int(2.950e17), MINIGOLFO_MAX_DISTINCT_ROWS),
        ("V11_hybrid_20L_d512", int(2.950e17), MINIGOLFO_MAX_DISTINCT_ROWS),
        ("P11_attnres_v11", int(2.000e16), 105_000),
        ("P11_hybrid_v11", int(2.000e16), 105_000),
        ("P11_control_std", int(2.000e16), 105_000),
    ]
    for preset, cap, dist_rows in specs:
        cfg, opt_kw = preset_config_v11(preset)
        batch = int(opt_kw.pop("batch"))
        max_epochs = float(opt_kw.pop("max_epochs"))
        for k in ("ema_slow", "ema_fast", "router_gamma"):
            opt_kw.pop(k, None)
        m = Sub1V11ForCausalLM(cfg)
        opt = NorMuonV4V11Optimizer(m, batch=batch, **opt_kw)
        steps, rep = max_steps_within_budget_v11(
            m, batch=batch, ctx=1000, muon_step_flops=opt.muon_step_flops(),
            budget=cap, max_distinct_rows=dist_rows, max_epochs=max_epochs,
        )
        assert rep["flops_total_strict"] <= cap <= MINIGOLFO_FLOPS_BUDGET
        assert rep["cumple_500k_estricto"]
        print(
            f"[{preset:20s}] L={cfg.num_hidden_layers:2d}(G={rep['n_global_layers']}/SWA={rep['n_swa_layers']}) "
            f"tot={rep['parametros_totales']/1e6:6.1f}M | act={rep['parametros_activos']/1e6:5.2f}M | "
            f"B={batch:3d} steps={steps:4d} ({rep['tokens']/1e6:5.1f}M tok, rep={rep['filas_repetidas']:6d}) | "
            f"attn={rep['flops_attn_causal']:.2e} muon={rep['flops_muon']:.2e} STRICT={rep['flops_total_strict']:.3e} <= {cap:.2e}"
        )
        del m, opt


if __name__ == "__main__":
    tok = ensure_tokenizer(ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json")
    test_block_chunked_swa_exact()
    test_causality_parity_and_eos()
    test_hf_export_and_optimizer(tok)
    test_flop_counter_parity()
    test_presets_budget()
    print("ALL V11 TESTS OK")
