"""Suite de pruebas estrictas para Sub1-V10: causalidad FP32 (incl. ROSA-2 y KN), paridad objective/forward, HF, FlopCounterMode y presets <= 500k."""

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

from sub1_golfo.v10_500k.configuration_v10 import Sub1V10Config
from sub1_golfo.v10_500k.flops_v10 import (
    MINIGOLFO_FLOPS_BUDGET,
    MINIGOLFO_MAX_DISTINCT_ROWS,
    audit_flops_v10,
    max_steps_within_budget_v10,
)
from sub1_golfo.v10_500k.modeling_v10 import Sub1V10ForCausalLM
from sub1_golfo.v10_500k.optim_v10 import NorMuonV4AdEMAMixOptimizer, WeightEMA
from sub1_golfo.v10_500k.train_v10 import build_lex_maps_utf8, ensure_tokenizer, preset_config_v10, save_v10_hf


def _small_v10_cfg() -> Sub1V10Config:
    return Sub1V10Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        xsa=True,
        head_gate=True,
        intra_doc_mask=True,
        input_mix_skip=True,
        value_residual=True,
        unet_skips=True,
        readout_skip=True,
        canon_conv_kernel=4,
        ffn_act="splinekan",
        num_experts=4,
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
        pointer_heads=4,
        pointer_dim=16,
        pointer_dist_buckets=16,
        pointer_null_key=True,
        pointer_mid_layer=1,
        canon_suffix_branch=True,
        z_loss_weight=0.0,
        logit_calib=True,
    )


def test_causality_parity_and_eos() -> None:
    torch.manual_seed(17)
    cfg = _small_v10_cfg()
    m = Sub1V10ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.05)

    x = torch.randint(2, 256, (2, 41))
    x[:, 0] = 1
    x[:, 20] = 1
    # Repetimos patrones dentro de cada documento para activar ROSA-0, ROSA-2, sufijos KN y puntero
    x[0, 10:15] = x[0, 3:8]
    x[0, 16:19] = x[0, 4:7]
    x[0, 30:35] = x[0, 22:27]
    x[1, 12:16] = x[1, 2:6]

    inp, tgt = x[:, :-1], x[:, 1:]
    with torch.no_grad():
        out_full = m(inp).logits
        lse_err = torch.logsumexp(out_full.float(), dim=-1).abs().max().item()
        assert lse_err < 1e-4, f"logsumexp != 0: {lse_err}"

        loss_fast = m.objective(inp, tgt).item()
        loss_ref = F.nll_loss(out_full.flatten(0, 1), tgt.flatten()).item()
        obj_diff = abs(loss_fast - loss_ref)
        assert obj_diff < 1e-4, f"Desajuste objective vs forward: {obj_diff}"

        max_prefix_diff = 0.0
        for t in (0, 1, 2, 5, 14, 18, 19, 20, 21, 25, 34, 39):
            pref = m(inp[:, : t + 1]).logits[:, -1, :]
            d = (out_full[:, t, :] - pref).abs().max().item()
            max_prefix_diff = max(max_prefix_diff, d)
        assert max_prefix_diff < 1e-4, f"Fuga causal detectada: {max_prefix_diff}"

        # Aislamiento estricto intra-documento (<eos> en pos 20)
        inp2 = inp.clone()
        inp2[:, 1:20] = torch.randint(2, 256, (2, 19))
        out2 = m(inp2).logits
        doc_leak = (out_full[:, 20:, :] - out2[:, 20:, :]).abs().max().item()
        assert doc_leak < 1e-4, f"Fuga entre documentos separados por <eos>: {doc_leak}"

        perm = torch.randperm(254)[:40] + 2
        inp_u = torch.cat([torch.tensor([1]), perm[:-1]]).unsqueeze(0)
        tgt_u = perm.unsqueeze(0)
        nll_u = m.objective(inp_u, tgt_u).item()
        assert nll_u > math.log(256) - 0.5, f"NLL sospechoso en secuencia única: {nll_u}"

    print(
        f"[V10 causality+parity+eos+ROSA2+KN] lse={lse_err:.2e} obj_diff={obj_diff:.2e} "
        f"prefix_diff={max_prefix_diff:.2e} doc_leak={doc_leak:.2e} OK"
    )


def test_hf_export_and_optimizer(tok_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _small_v10_cfg()
    cfg.vocab_size = 16384
    cfg.moe_aux_weight = 0.005
    cfg.z_loss_weight = 1e-4
    m = Sub1V10ForCausalLM(cfg)
    maps = build_lex_maps_utf8(tok_path)
    # Verifica que <bos>=0 y <eos>=1 solo se mapean a sí mismos en los 4 mapas
    for mp in maps:
        assert int(mp[0].item()) == 0 and int(mp[1].item()) == 1
        assert int((mp == 1).sum().item()) == 1
    m.set_lex_maps(*maps)

    opt = NorMuonV4AdEMAMixOptimizer(m, batch=4, ademamix_t_warmup=5)
    ema = WeightEMA(m, min_alpha=0.1)

    for step in range(3):
        x = torch.randint(2, 16384, (2, 25))
        x[:, 0] = 1
        rw = torch.tensor([0.8, 1.2], dtype=torch.float32)
        rrw = torch.tensor([0.6, 1.4], dtype=torch.float32)
        opt.zero_grad()
        loss = m.objective(x[:, :-1], x[:, 1:], row_weights=rw, router_row_weights=rrw, global_rw_norm=True)
        loss.backward()
        opt.step(step, 10)
        m.update_moe_biases()
        ema.update(m, step + 1)

    # Verifica state_dict / load_state_dict del optimizador híbrido
    opt_sd = opt.state_dict()
    opt.load_state_dict(opt_sd)

    m.eval()
    x_eval = torch.randint(2, 16384, (2, 24))
    x_eval[:, 0] = 1
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ck_100"
        save_v10_hf(m, out, tok_path, state_dict_override=ema.export_state_dict(m))
        hf = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
        assert "--" not in str(hf.config.auto_map)

        m_ref = Sub1V10ForCausalLM(cfg).eval()
        m_ref.load_state_dict(ema.export_state_dict(m), strict=True)
        m_ref.to(torch.bfloat16)
        hf.to(torch.bfloat16)
        with torch.no_grad():
            y_ref = m_ref(x_eval).logits
            y_hf = hf(x_eval).logits
            mask = torch.ones_like(x_eval)
            mask[1, 16:] = 0
            y_pad = hf(x_eval, attention_mask=mask).logits
            pad_diff = (y_pad[0] - y_hf[0]).abs().max().item()
            assert pad_diff < 1e-4, f"Padding afectó fila 0: {pad_diff}"
        diff = (y_ref - y_hf).abs().max().item()
        assert diff < 1e-4, f"Paridad HF falló: {diff}"
        print(f"[V10 hf export + NorMuonV4+AdEMAMix + EMA] diff={diff:.2e} pad_diff={pad_diff:.2e} OK")


def test_flop_counter_parity() -> None:
    """Comprueba que audit_flops_v10 coincide al <2% con PyTorch FlopCounterMode (SDPBackend.MATH) incluso a ctx=128."""
    torch.manual_seed(7)
    cfg = _small_v10_cfg()
    cfg.max_position_embeddings = 128
    cfg.canon_conv_kernel = 0
    cfg.engram_conv_kernel = 0
    m = Sub1V10ForCausalLM(cfg)
    x = torch.randint(2, cfg.vocab_size, (1, 129))
    x[:, 0] = 1

    with FlopCounterMode(display=False) as fc:
        with sdpa_kernel(SDPBackend.MATH):
            loss = m.objective(x[:, :-1], x[:, 1:])
        loss.backward()

    fc_full = fc.get_total_flops()
    rep = audit_flops_v10(m, tokens=128, steps=1, muon_step_flops=0, ctx=128)
    anal_full = rep["flops_6nd"] + rep["flops_attn_full"] + rep["flops_ptr_full"]
    ratio = anal_full / max(fc_full, 1)
    assert 0.995 <= ratio <= 1.03, f"Desajuste FlopCounterMode: fc={fc_full:,} vs anal={anal_full:,} (ratio={ratio:.4f})"
    print(f"[V10 FlopCounterMode parity ctx=128] fc_full={fc_full:,} | anal_full={anal_full:,} | ratio={ratio:.4f} OK")


def test_presets_budget() -> None:
    specs = [
        ("V10_1ep_18L_d640", int(2.950e17), MINIGOLFO_MAX_DISTINCT_ROWS),
        ("V10_15ep_16L_d512", int(2.950e17), MINIGOLFO_MAX_DISTINCT_ROWS),
        ("V10_2ep_14L_d448", int(2.950e17), MINIGOLFO_MAX_DISTINCT_ROWS),
        ("P10_1ep", int(2.950e16), 160_000),
        ("P10_15ep", int(2.950e16), 160_000),
        ("P10_2ep", int(2.950e16), 160_000),
    ]
    for preset, cap, dist_rows in specs:
        cfg, opt_kw = preset_config_v10(preset)
        batch = int(opt_kw.pop("batch"))
        max_epochs = float(opt_kw.pop("max_epochs"))
        opt_kw.pop("ema_alpha", None)
        opt_kw.pop("router_gamma", None)
        m = Sub1V10ForCausalLM(cfg)
        opt = NorMuonV4AdEMAMixOptimizer(m, batch=batch, **opt_kw)
        steps, rep = max_steps_within_budget_v10(
            m,
            batch=batch,
            ctx=1000,
            muon_step_flops=opt.muon_step_flops(),
            budget=cap,
            max_distinct_rows=dist_rows,
            max_epochs=max_epochs,
        )
        assert rep["flops_total_strict"] <= cap <= MINIGOLFO_FLOPS_BUDGET
        assert rep["cumple_500k_estricto"]
        dn = rep["tokens"] / max(rep["parametros_activos"], 1)
        print(
            f"[{preset:18s}] tot={rep['parametros_totales']/1e6:6.1f}M | act={rep['parametros_activos']/1e6:5.2f}M | "
            f"D/N={dn:5.2f} | B={batch:3d} steps={steps:5d} ({rep['tokens']/1e6:6.1f}M tok, rep={rep['filas_repetidas']:6d}) | "
            f"STRICT={rep['flops_total_strict']:.3e} <= {cap:.2e}"
        )
        del m, opt


if __name__ == "__main__":
    tok = ensure_tokenizer(ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json")
    test_causality_parity_and_eos()
    test_hf_export_and_optimizer(tok)
    test_flop_counter_parity()
    test_presets_budget()
    print("ALL V10 TESTS OK")
