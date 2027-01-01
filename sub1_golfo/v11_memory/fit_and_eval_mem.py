#!/usr/bin/env python3
"""Ajuste out-of-index de la compuerta bayesiana causal + empaquetado HF + evaluación lm_eval v1.2 para Sub1-V11 + Memoria."""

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

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sub1_golfo.v11_hybrid.modeling_v11 import doc_ids_from_eos
from sub1_golfo.v11_memory.configuration_v11_mem import Sub1V11MemConfig
from sub1_golfo.v11_memory.modeling_v11_mem import (
    CorpusSuffixMemoryModule,
    Sub1V11MemForCausalLM,
    _causal_doc_ema,
)


def read_index_shapes(idx_dir: Path) -> tuple[int, int, dict[str, list[int]]]:
    corp_len = (idx_dir / "sa_corpus.i16").stat().st_size // 2
    sa_len = (idx_dir / "sa_idx.i32").stat().st_size // 4
    shapes: dict[str, list[int]] = {}
    for n in (3, 4, 5, 6, 7):
        n_ent = (idx_dir / f"hot_n{n}_lo.i32").stat().st_size // 4
        n_it = (idx_dir / f"hot_n{n}_tok.i16").stat().st_size // 2
        shapes[str(n)] = [int(n_ent), int(n_it)]
    return int(corp_len), int(sa_len), shapes


def load_index_into_module(mem: CorpusSuffixMemoryModule, idx_dir: Path) -> None:
    sa_corp = np.fromfile(idx_dir / "sa_corpus.i16", dtype=np.int16)
    sa_idx = np.fromfile(idx_dir / "sa_idx.i32", dtype=np.int32)
    sa_b1 = np.fromfile(idx_dir / "sa_bucket1.i32", dtype=np.int32)
    mem.sa_corpus.copy_(torch.from_numpy(sa_corp))
    mem.sa_idx.copy_(torch.from_numpy(sa_idx))
    mem.sa_bucket1.copy_(torch.from_numpy(sa_b1[: mem.sa_bucket1.size(0)]))
    for n in (3, 4, 5, 6, 7):
        pfx = idx_dir / f"hot_n{n}"
        for suf, dt in (
            ("lo", np.int32),
            ("b", np.int32),
            ("u", np.int32),
            ("off", np.int32),
            ("tok", np.int16),
            ("cnt", np.int32),
        ):
            ext = "i32" if dt == np.int32 else "i16"
            arr = np.fromfile(f"{pfx}_{suf}.{ext}", dtype=dt)
            buf = getattr(mem, f"hot_n{n}_{suf}")
            if arr.size > 0:
                buf.copy_(torch.from_numpy(arr))


def compute_batch_nll(
    mem: CorpusSuffixMemoryModule,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cálculo exacto y diferenciable de NLL(mezcla) y NLL(red sola) sobre un mini-lote cacheado (0 matmul de red!)."""
    ids = batch["ids"].to(device, dtype=torch.int64)                   # [B, T]
    y = batch["y"].to(device, dtype=torch.int64)                       # [B, T]
    doc_id = batch["doc_id"].to(device, dtype=torch.int64)             # [B, T]
    p_net_y = batch["p_net_y"].to(device, dtype=torch.float32)         # [B, T]
    p_net_prev = batch["p_net_prev"].to(device, dtype=torch.float32)   # [B, T-1]
    net_ent = batch["net_ent"].to(device, dtype=torch.float32)         # [B, T]
    net_top1 = batch["net_top1"].to(device, dtype=torch.float32)       # [B, T]
    band_toks = batch["band_toks"].to(device, dtype=torch.int64)       # [6, B, T, K]
    band_cnts = batch["band_cnts"].to(device, dtype=torch.float32)     # [6, B, T, K]
    band_B = batch["band_B"].to(device, dtype=torch.float32)           # [6, B, T]
    band_U = batch["band_U"].to(device, dtype=torch.float32)           # [6, B, T]
    p_net_gather = batch["p_net_gather"].to(device, dtype=torch.float32)  # [6, B, T, K]
    best_long_len = batch["best_long_len"].to(device, dtype=torch.float32)
    verb_streak = batch["verb_streak"].to(device, dtype=torch.float32)

    b, t = ids.shape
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

    pos_t = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t)
    doc_start_mask = torch.zeros((b, t), device=device, dtype=torch.bool)
    doc_start_mask[:, 0] = True
    if t > 1:
        doc_start_mask[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
    last_ds = torch.where(doc_start_mask, pos_t, torch.zeros_like(pos_t)).cummax(dim=-1).values
    pos_in_doc = torch.log1p((pos_t - last_ds).float()) / 7.0

    prev_llr_short = torch.zeros((b, t), device=device, dtype=torch.float32)
    prev_llr_long = torch.zeros((b, t), device=device, dtype=torch.float32)
    prev_hit_long = torch.zeros((b, t), device=device, dtype=torch.float32)
    prev_was_long = torch.zeros((b, t), device=device, dtype=torch.float32)

    if t > 1:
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
        ord_idx_s = (has_prev[:4].float() * torch.arange(1, 5, device=device).view(4, 1, 1)).argmax(dim=0)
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
    band_absent = torch.cat([torch.zeros((b, t, 1), device=device, dtype=torch.bool), ~has_b.permute(1, 2, 0)], dim=-1)
    g_logits = g_logits.masked_fill(band_absent, -1e9)
    w = F.softmax(g_logits, dim=-1)

    w_net = w[..., 0]
    w_mem = w[..., 1:].permute(2, 0, 1)  # [6, B, T]
    net_scale = w_net + (w_mem * (1.0 - M_o)).sum(dim=0)

    # Probabilidad exacta asignada al target y_t por cada banda
    eq_y = (band_toks == y[None, :, :, None]) & (p_tilde > 0.0)
    p_mem_y = (p_tilde * eq_y.float()).sum(dim=-1)  # [6, B, T]
    p_final_y = p_net_y * net_scale + (w_mem * p_mem_y).sum(dim=0)

    nll_mix = -p_final_y.clamp_min(1e-30).log().mean()
    nll_net = -p_net_y.clamp_min(1e-30).log().mean()
    return nll_mix, nll_net


def extract_calibration_batches(
    base_ck_dir: Path,
    cal_idx_dir: Path,
    tok_mm: np.memmap,
    cal_start: int,
    cal_end: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[dict[str, torch.Tensor]], Sub1V11MemConfig]:
    t0 = time.time()
    corp_len, sa_len, hot_shapes = read_index_shapes(cal_idx_dir)
    base_cfg_dict = json.loads((base_ck_dir / "config.json").read_text(encoding="utf-8"))
    base_cfg_dict.pop("auto_map", None)
    base_cfg_dict.pop("model_type", None)
    base_cfg_dict.pop("architectures", None)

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

    # Cargar red base en BF16 en RTX 3060 (~1.73 GB) + índice de calibración en GPU (~3.1 GB) -> total ~4.9 GB!
    base_model = AutoModelForCausalLM.from_pretrained(
        base_ck_dir, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device).eval()

    mem_mod = CorpusSuffixMemoryModule(mem_cfg).to(device).eval()
    load_index_into_module(mem_mod, cal_idx_dir)

    batches: list[dict[str, torch.Tensor]] = []
    n_rows = cal_end - cal_start
    with torch.no_grad():
        for s0 in range(cal_start, cal_end, batch_size):
            s1 = min(cal_end, s0 + batch_size)
            arr = np.asarray(tok_mm[s0:s1], dtype=np.int64)  # [B, 1001]
            full = torch.from_numpy(arr).to(device)
            inp = full[:, :-1]  # [B, 1000]
            tgt = full[:, 1:]   # [B, 1000]
            doc_id = doc_ids_from_eos(inp, 1)

            logp_net = base_model(inp).logits.float()
            p_net = logp_net.exp()
            v = p_net.size(-1)

            p_net_y = torch.gather(p_net, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
            p_net_prev = torch.gather(p_net[:, :-1, :], dim=-1, index=inp[:, 1:].unsqueeze(-1)).squeeze(-1)
            net_ent = -(p_net * logp_net).sum(dim=-1) / math.log(float(v))
            net_top1 = p_net.max(dim=-1).values

            raw = mem_mod.extract_raw_bands(inp, doc_id)
            p_net_exp = p_net.unsqueeze(0).expand(mem_mod.NUM_BANDS, inp.size(0), inp.size(1), v)
            p_net_gather = torch.gather(p_net_exp, dim=-1, index=raw["band_toks"].long())

            batches.append(
                {
                    "ids": inp.cpu().to(torch.int16),
                    "y": tgt.cpu().to(torch.int16),
                    "doc_id": doc_id.cpu().to(torch.int16),
                    "p_net_y": p_net_y.cpu(),
                    "p_net_prev": p_net_prev.cpu(),
                    "net_ent": net_ent.cpu().to(torch.float16),
                    "net_top1": net_top1.cpu().to(torch.float16),
                    "band_toks": raw["band_toks"].cpu(),
                    "band_cnts": raw["band_cnts"].cpu(),
                    "band_B": raw["band_B"].cpu(),
                    "band_U": raw["band_U"].cpu(),
                    "p_net_gather": p_net_gather.cpu().to(torch.float16),
                    "best_long_len": raw["best_long_len"].cpu().to(torch.int16),
                    "verb_streak": raw["verb_streak"].cpu().to(torch.float16),
                }
            )
            done = s1 - cal_start
            if done % 400 == 0 or done == n_rows:
                print(f"  [CalExtract] {done}/{n_rows} rows ({time.time() - t0:.1f}s)", flush=True)

    del base_model, mem_mod
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return batches, mem_cfg


def fit_gate(
    batches: list[dict[str, torch.Tensor]],
    mem_cfg: Sub1V11MemConfig,
    device: torch.device,
    epochs: int = 18,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    # Solo instanciamos los parámetros ligeros de la compuerta (sin buffers gigantes!)
    tiny_cfg = Sub1V11MemConfig.from_dict(mem_cfg.to_dict())
    tiny_cfg.mem_corpus_len = 1
    tiny_cfg.mem_sa_len = 1
    tiny_cfg.mem_hot_shapes = {str(n): [0, 0] for n in (3, 4, 5, 6, 7)}
    gate_mod = CorpusSuffixMemoryModule(tiny_cfg).to(device)

    n_b = len(batches)
    n_val = max(1, int(round(n_b * 0.20)))
    train_b = batches[:-n_val]
    val_b = batches[-n_val:]

    opt = torch.optim.AdamW(gate_mod.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_b), eta_min=1e-4)

    best_val = float("inf")
    best_sd: dict[str, torch.Tensor] = {}

    def eval_split(split: list[dict[str, torch.Tensor]]) -> tuple[float, float]:
        gate_mod.eval()
        tot_m = 0.0
        tot_n = 0.0
        with torch.no_grad():
            for bt in split:
                nm, nn_ = compute_batch_nll(gate_mod, bt, device)
                tot_m += nm.item()
                tot_n += nn_.item()
        return tot_m / len(split), tot_n / len(split)

    v0_m, v0_n = eval_split(val_b)
    print(f"  [GateFit] init val nll_net={v0_n:.5f} | nll_mix={v0_m:.5f} (delta={v0_m - v0_n:+.5f})", flush=True)

    for ep in range(1, epochs + 1):
        gate_mod.train()
        perm = torch.randperm(len(train_b)).tolist()
        tr_m = 0.0
        for bi in perm:
            opt.zero_grad(set_to_none=True)
            nm, _ = compute_batch_nll(gate_mod, train_b[bi], device)
            nm.backward()
            torch.nn.utils.clip_grad_norm_(gate_mod.parameters(), 2.0)
            opt.step()
            sched.step()
            tr_m += nm.item()
        vm, vn = eval_split(val_b)
        if vm < best_val:
            best_val = vm
            best_sd = {k: v.detach().cpu().clone() for k, v in gate_mod.named_parameters()}
        if ep in (1, 5, 10, 15, epochs):
            al = F.softplus(gate_mod.alpha_raw).detach().cpu().tolist()
            ds = (0.85 * torch.sigmoid(gate_mod.discount_logit)).detach().cpu().tolist()
            print(
                f"  [GateFit ep {ep:2d}/{epochs}] tr={tr_m/len(train_b):.5f} val_mix={vm:.5f} vs val_net={vn:.5f} "
                f"(delta={vm - vn:+.5f} nats) | alpha={[round(x,2) for x in al]} d={[round(x,2) for x in ds]}",
                flush=True,
            )

    print(f"  [GateFit BEST] val_mix={best_val:.5f} vs val_net={v0_n:.5f} (delta={best_val - v0_n:+.5f} nats)", flush=True)
    return best_sd


def pack_hf_checkpoint(
    base_ck_dir: Path,
    full_idx_dir: Path,
    gate_params: dict[str, torch.Tensor],
    out_ck_dir: Path,
) -> None:
    out_ck_dir.mkdir(parents=True, exist_ok=True)
    corp_len, sa_len, hot_shapes = read_index_shapes(full_idx_dir)
    base_cfg_dict = json.loads((base_ck_dir / "config.json").read_text(encoding="utf-8"))
    base_cfg_dict.pop("auto_map", None)
    base_cfg_dict.pop("model_type", None)
    base_cfg_dict.pop("architectures", None)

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
    mem_cfg.auto_map = {
        "AutoConfig": "configuration_v11_mem.Sub1V11MemConfig",
        "AutoModelForCausalLM": "modeling_v11_mem.Sub1V11MemForCausalLM",
    }

    # Cargar pesos entrenados exactos de base_ck_dir (bf16) sin tocarlos!
    base_model = AutoModelForCausalLM.from_pretrained(
        base_ck_dir, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    base_sd = base_model.state_dict()
    del base_model
    gc.collect()

    full_model = Sub1V11MemForCausalLM(mem_cfg).to(torch.bfloat16)
    missing, unexpected = full_model.load_state_dict(base_sd, strict=False)
    assert not unexpected, f"Claves inesperadas: {unexpected}"
    assert all(k.startswith("corpus_memory.") for k in missing), f"Faltan pesos base: {missing}"
    del base_sd
    gc.collect()

    assert full_model.corpus_memory is not None
    # Mantener parámetros ligeros de compuerta en FP32 o BF16 (BF16 es uniforme con save_pretrained, cast interno a float32)
    with torch.no_grad():
        for k, v in gate_params.items():
            param = dict(full_model.corpus_memory.named_parameters())[k]
            param.copy_(v.to(param.dtype))
    load_index_into_module(full_model.corpus_memory, full_idx_dir)

    full_model.save_pretrained(out_ck_dir, safe_serialization=True, max_shard_size="4GB")
    del full_model
    gc.collect()

    # Copiar archivos autocontenidos (.py + tokenizer)
    v11_dir = ROOT / "sub1_golfo" / "v11_hybrid"
    mem_dir = ROOT / "sub1_golfo" / "v11_memory"
    shutil.copyfile(v11_dir / "configuration_v11.py", out_ck_dir / "configuration_v11.py")
    shutil.copyfile(v11_dir / "modeling_v11.py", out_ck_dir / "modeling_v11.py")
    shutil.copyfile(mem_dir / "configuration_v11_mem.py", out_ck_dir / "configuration_v11_mem.py")
    shutil.copyfile(mem_dir / "modeling_v11_mem.py", out_ck_dir / "modeling_v11_mem.py")
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (base_ck_dir / fname).exists():
            shutil.copyfile(base_ck_dir / fname, out_ck_dir / fname)
    print(f"  [PackHF] Guardado en {out_ck_dir}", flush=True)


def run_lm_eval(ck_dir: Path, eval_dir: Path, pg_dir: Path, batch_size: int = 8) -> str:
    eval_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=bfloat16",
        "--tasks",
        "spanislm_bpb_heldout",
        "--include_path",
        str(pg_dir / "evals" / "bpb_heldout" / "tasks"),
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(eval_dir),
    ]
    t0 = time.time()
    print(f"  [lm_eval] Evaluando {ck_dir.name} (batch_size={batch_size})...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = subprocess.check_output(
        [sys.executable, str(pg_dir / "evals" / "bpb_heldout" / "tools" / "bpb_ponderado.py"), str(eval_dir)],
        text=True,
    )
    (eval_dir / "bpb_ponderado.txt").write_text(out, encoding="utf-8")
    print(f"  [lm_eval {ck_dir.name} in {time.time() - t0:.1f}s]\n{out.strip()}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", required=True, help="Nombre del corte (ck_100, ck_075, ck_050, ck_025, ck_010)")
    ap.add_argument("--n-seen", type=int, required=True, help="Filas distintas vistas hasta este corte (<= 500000)")
    ap.add_argument("--cal-rows", type=int, default=2000)
    ap.add_argument("--base-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--shard-toks", type=Path, required=True)
    ap.add_argument("--pg-dir", type=Path, required=True)
    ap.add_argument("--cal-idx-dir", type=Path, default=None)
    ap.add_argument("--full-idx-dir", type=Path, default=None)
    ap.add_argument("--keep-packed", action="store_true", help="Conserva el ck empacado en disco tras lm_eval")
    ap.add_argument("--reuse-gate", action="store_true", help="Reutiliza gate_ck_XXX.pt si ya existe")
    ap.add_argument("--eval-batch", type=int, default=8)
    args = ap.parse_args()

    assert 2000 < args.n_seen <= 500_000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bin_path = Path.home() / "build_suffix_index"

    base_ck = args.base_root / args.ck
    out_ck = args.out_root / args.ck
    eval_dir = args.out_root / "evals" / args.ck
    gate_file = args.out_root / f"gate_{args.ck}.pt"
    args.out_root.mkdir(parents=True, exist_ok=True)

    cal_end = args.n_seen
    cal_start = args.n_seen - args.cal_rows
    tmp_root = Path.home() / "v11_idx_work"
    tmp_root.mkdir(parents=True, exist_ok=True)

    if args.reuse_gate and gate_file.exists():
        print(f"[{args.ck}] Reutilizando compuerta ya ajustada: {gate_file}", flush=True)
        gate_params = torch.load(gate_file, map_location="cpu", weights_only=True)
    else:
        cal_idx = args.cal_idx_dir or (tmp_root / f"cal_{cal_start}")
        own_cal = args.cal_idx_dir is None
        if not (cal_idx / "sa_idx.i32").exists():
            cal_idx.mkdir(parents=True, exist_ok=True)
            print(f"[{args.ck}] Construyendo índice de calibración [0, {cal_start})...", flush=True)
            subprocess.run([str(bin_path), str(args.shard_toks), str(cal_start), str(cal_idx), "48", "24"], check=True)

        tok_mm = np.memmap(args.shard_toks, dtype=np.uint16, mode="r", shape=(500_000, 1001))
        print(f"[{args.ck}] Extrayendo calibración out-of-index [{cal_start}, {cal_end}) en {device}...", flush=True)
        batches, mem_cfg = extract_calibration_batches(
            base_ck, cal_idx, tok_mm, cal_start, cal_end, batch_size=8, device=device
        )
        if own_cal:
            shutil.rmtree(cal_idx, ignore_errors=True)

        gate_params = fit_gate(batches, mem_cfg, device=device, epochs=18, lr=3e-3, seed=42)
        torch.save(gate_params, gate_file)
        del batches
        gc.collect()

    full_idx = args.full_idx_dir or (tmp_root / f"full_{args.n_seen}")
    own_full = args.full_idx_dir is None
    if not (full_idx / "sa_idx.i32").exists():
        full_idx.mkdir(parents=True, exist_ok=True)
        print(f"[{args.ck}] Construyendo índice final completo [0, {args.n_seen})...", flush=True)
        subprocess.run([str(bin_path), str(args.shard_toks), str(args.n_seen), str(full_idx), "48", "24"], check=True)

    pack_hf_checkpoint(base_ck, full_idx, gate_params, out_ck)
    if own_full:
        shutil.rmtree(full_idx, ignore_errors=True)

    run_lm_eval(out_ck, eval_dir, args.pg_dir, batch_size=args.eval_batch)
    if not args.keep_packed:
        shutil.rmtree(out_ck, ignore_errors=True)
        print(f"  [Cleanup] Eliminado temporal {out_ck} para preservar disco (gate + eval conservados)", flush=True)


if __name__ == "__main__":
    main()
