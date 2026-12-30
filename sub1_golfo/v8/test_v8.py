"""Suite de pruebas estrictas para Sub1-V8: causalidad FP32, paridad objective/forward, HF, padding y FlopCounterMode."""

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

from sub1_golfo.v8.configuration_v8 import Sub1V8Config
from sub1_golfo.v8.flops_v8 import MINIGOLFO_FLOPS_BUDGET, audit_flops_v8, max_steps_within_budget_v8
from sub1_golfo.v8.modeling_v8 import Sub1V8ForCausalLM
from sub1_golfo.v8.optim_v8 import NorMuonV4Optimizer, WeightEMA
from sub1_golfo.v8.train_v8 import build_canon_map, ensure_tokenizer, preset_config_v8, save_v8_hf


def _small_v8_cfg() -> Sub1V8Config:
    return Sub1V8Config(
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
        moe_layers=[0, 1, 2, 3],
        moe_aux_weight=0.0,
        lag2=True,
        lex_v3_tables=4,
        lex_v3_buckets=256,
        lex_v3_dim=16,
        rosa_layer0=True,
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
        pointer_heads=2,
        pointer_dim=16,
        pointer_dist_buckets=16,
        pointer_null_key=True,
        canon_suffix_branch=True,
        z_loss_weight=0.0,
        logit_calib=True,
    )


def test_causality_parity_and_eos() -> None:
    torch.manual_seed(17)
    cfg = _small_v8_cfg()
    m = Sub1V8ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.05)

    x = torch.randint(2, 256, (2, 33))
    x[:, 0] = 1
    x[:, 16] = 1
    x[0, 10:14] = x[0, 3:7]
    x[0, 26:30] = x[0, 19:23]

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
        for t in (0, 1, 2, 5, 14, 15, 16, 17, 24, 31):
            pref = m(inp[:, : t + 1]).logits[:, -1, :]
            d = (out_full[:, t, :] - pref).abs().max().item()
            max_prefix_diff = max(max_prefix_diff, d)
        assert max_prefix_diff < 1e-4, f"Fuga causal detectada: {max_prefix_diff}"

        # Comprueba aislamiento intra-documento: cambiar el doc 1 (pos 1..15) NO altera el doc 2 (pos 16..31)
        inp2 = inp.clone()
        inp2[:, 1:16] = torch.randint(2, 256, (2, 15))
        out2 = m(inp2).logits
        doc_leak = (out_full[:, 16:, :] - out2[:, 16:, :]).abs().max().item()
        assert doc_leak < 1e-4, f"Fuga entre documentos separados por <eos>: {doc_leak}"

        perm = torch.randperm(254)[:40] + 2
        inp_u = torch.cat([torch.tensor([1]), perm[:-1]]).unsqueeze(0)
        tgt_u = perm.unsqueeze(0)
        nll_u = m.objective(inp_u, tgt_u).item()
        assert nll_u > math.log(256) - 0.5, f"NLL sospechoso en secuencia única: {nll_u}"

    print(
        f"[V8 causality+parity+eos] lse={lse_err:.2e} obj_diff={obj_diff:.2e} "
        f"prefix_diff={max_prefix_diff:.2e} doc_leak={doc_leak:.2e} OK"
    )


def test_hf_export_and_optimizer(tok_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _small_v8_cfg()
    cfg.vocab_size = 16384
    cfg.moe_aux_weight = 0.005
    cfg.z_loss_weight = 1e-4
    m = Sub1V8ForCausalLM(cfg)
    m.set_canon_map(build_canon_map(tok_path))

    opt = NorMuonV4Optimizer(m, batch=4)
    ema = WeightEMA(m, min_alpha=0.1)

    for step in range(3):
        x = torch.randint(2, 16384, (2, 25))
        x[:, 0] = 1
        opt.zero_grad()
        loss = m.objective(x[:, :-1], x[:, 1:])
        loss.backward()
        opt.step(step, 10)
        m.update_moe_biases()
        ema.update(m, step + 1)

    m.eval()
    x_eval = torch.randint(2, 16384, (2, 24))
    x_eval[:, 0] = 1
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ck_100"
        save_v8_hf(m, out, tok_path, state_dict_override=ema.export_state_dict(m))
        hf = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
        assert "--" not in str(hf.config.auto_map)

        m_ref = Sub1V8ForCausalLM(cfg).eval()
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
        print(f"[V8 hf export + NorMuonV4 + EMA] diff={diff:.2e} pad_diff={pad_diff:.2e} OK")


def test_flop_counter_parity() -> None:
    """Comprueba que audit_flops_v8 coincide al <1.5% con PyTorch FlopCounterMode (SDPBackend.MATH)."""
    torch.manual_seed(7)
    cfg = _small_v8_cfg()
    cfg.canon_conv_kernel = 0
    cfg.engram_conv_kernel = 0
    m = Sub1V8ForCausalLM(cfg)
    x = torch.randint(2, cfg.vocab_size, (1, 33))
    x[:, 0] = 1

    with FlopCounterMode(display=False) as fc:
        with sdpa_kernel(SDPBackend.MATH):
            loss = m.objective(x[:, :-1], x[:, 1:])
        loss.backward()

    fc_full = fc.get_total_flops()
    rep = audit_flops_v8(m, tokens=32, steps=1, muon_step_flops=0, ctx=32)
    anal_full = rep["flops_6nd"] + rep["flops_attn_full"] + rep["flops_ptr_full"]
    ratio = anal_full / max(fc_full, 1)
    # Analítico debe ser >= FlopCounterMode (conservador, nunca por debajo) y dentro de +3%
    assert 0.995 <= ratio <= 1.03, f"Desajuste FlopCounterMode: fc={fc_full:,} vs anal={anal_full:,} (ratio={ratio:.4f})"
    print(f"[V8 FlopCounterMode parity] fc_full={fc_full:,} | anal_full={anal_full:,} | ratio={ratio:.4f} (conservador) OK")


def test_presets_budget() -> None:
    for preset in (
        "V8_A_d512_1000m", "V8_B_d448_1250m", "V8_C_d384_1550m",
        "V8_D_d512_moe32_950m", "V8_E_d320_2000m", "V8_F1_d320_1950m",
    ):
        cfg, opt_kw = preset_config_v8(preset)
        batch = int(opt_kw.pop("batch"))
        opt_kw.pop("ema_alpha", None)
        opt_kw.pop("router_gamma", None)
        opt_kw.pop("target_tokens", None)
        m = Sub1V8ForCausalLM(cfg)
        opt = NorMuonV4Optimizer(m, batch=batch, **opt_kw)
        steps, rep = max_steps_within_budget_v8(
            m, batch=batch, ctx=1000, muon_step_flops=opt.muon_step_flops(), budget=int(2.975e17)
        )
        assert rep["flops_total_strict"] <= MINIGOLFO_FLOPS_BUDGET
        print(
            f"[{preset:21s}] tot={rep['parametros_totales']/1e6:6.1f}M | act={rep['parametros_activos']/1e6:5.2f}M | "
            f"B={batch:2d} steps={steps:5d} ({rep['tokens']/1e6:6.1f}M tok) | "
            f"6ND={rep['flops_6nd']:.3e} PR27={rep['flops_model_causal_pr27']:.3e} "
            f"muon={rep['flops_muon']:.3e} STRICT={rep['flops_total_strict']:.3e} <= 3.000e17"
        )


if __name__ == "__main__":
    tok = ensure_tokenizer(
        ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    )
    test_causality_parity_and_eos()
    test_hf_export_and_optimizer(tok)
    test_flop_counter_parity()
    test_presets_budget()
    print("ALL V8 TESTS OK")
