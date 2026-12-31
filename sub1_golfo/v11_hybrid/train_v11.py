#!/usr/bin/env python3
"""Entrenamiento reproducible Sub1-V11 (Híbrido SWA-128/Global + mHC + MoE-128 + Engram-to-Logits, <= 500k filas)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sub1_golfo.v11_hybrid.configuration_v11 import Sub1V11Config
from sub1_golfo.v11_hybrid.flops_v11 import (
    MINIGOLFO_FLOPS_BUDGET,
    MINIGOLFO_MAX_DISTINCT_ROWS,
    audit_flops_v11,
    max_steps_within_budget_v11,
)
from sub1_golfo.v11_hybrid.modeling_v11 import EngramV11Module, Sub1V11Block, Sub1V11ForCausalLM
from sub1_golfo.v11_hybrid.optim_v11 import DualWeightEMA, NorMuonV4V11Optimizer

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/main/"
    "tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
VOCAB = 16384
CTX = 1000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)

LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_R = {"es": 4.18, "ca": 3.74, "gl": 3.72, "eu": 3.31}
LANG_MAP = {"es": 0, "ca": 1, "gl": 2, "eu": 3}


def ensure_tokenizer(tok_path: Path) -> Path:
    if not tok_path.exists():
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    digest = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    assert digest == TOKENIZER_SHA256, f"SHA-256 inesperado en {tok_path}: {digest}"
    return tok_path


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _decode_bytelevel(piece: str, u2b: dict[str, int]) -> str:
    raw = bytearray()
    for ch in piece:
        b = u2b.get(ch)
        if b is not None:
            raw.append(b)
        else:
            raw.extend(ch.encode("utf-8", errors="ignore"))
    return raw.decode("utf-8", errors="replace")


def _strip_accents_keep_tilde(text: str) -> str:
    out = []
    for ch in text:
        if ch in ("ñ", "Ñ", "ç", "Ç"):
            out.append(ch.lower())
            continue
        decomp = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
        out.append(base.lower())
    return "".join(out)


def build_lex_maps_utf8(
    tok_path: Path, vocab_size: int = VOCAB
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    inv = {int(v): k for k, v in vocab.items()}
    added = {int(a["id"]): a["content"] for a in data.get("added_tokens", [])}
    inv.update(added)

    u2b = _gpt2_unicode_to_bytes()
    seen_canon: dict[str, int] = {}
    seen_suf3: dict[str, int] = {}
    seen_pre3: dict[str, int] = {}
    seen_suf4: dict[str, int] = {}

    canon_map = torch.arange(vocab_size, dtype=torch.int32)
    suf3_map = torch.arange(vocab_size, dtype=torch.int32)
    pre3_map = torch.arange(vocab_size, dtype=torch.int32)
    suf4_map = torch.arange(vocab_size, dtype=torch.int32)

    for tid in range(vocab_size):
        if tid in (0, 1):
            canon_map[tid] = suf3_map[tid] = pre3_map[tid] = suf4_map[tid] = tid
            continue
        piece = inv.get(tid, f"<unk_{tid}>")
        decoded = _decode_bytelevel(piece, u2b)
        normed = unicodedata.normalize("NFKC", decoded)
        stripped = normed.lstrip(" \t\n\r▁")
        core = _strip_accents_keep_tilde(stripped if stripped else normed)

        k_canon = core if core else f"raw_{tid}"
        if k_canon not in seen_canon:
            seen_canon[k_canon] = tid
        canon_map[tid] = seen_canon[k_canon]

        k_suf3 = core[-3:] if len(core) >= 3 else core
        if k_suf3 not in seen_suf3:
            seen_suf3[k_suf3] = tid
        suf3_map[tid] = seen_suf3[k_suf3]

        k_pre3 = core[:3] if len(core) >= 3 else core
        if k_pre3 not in seen_pre3:
            seen_pre3[k_pre3] = tid
        pre3_map[tid] = seen_pre3[k_pre3]

        k_suf4 = core[-4:] if len(core) >= 4 else core
        if k_suf4 not in seen_suf4:
            seen_suf4[k_suf4] = tid
        suf4_map[tid] = seen_suf4[k_suf4]

    return canon_map, suf3_map, pre3_map, suf4_map


class SingleShard500k:
    """Lector secuencial estricto sobre shard 0 (<= 500.000 filas distintas) con wrap ordenado."""

    def __init__(self, cache_dir: Path, distinct_rows: int = MINIGOLFO_MAX_DISTINCT_ROWS) -> None:
        assert 1 <= distinct_rows <= MINIGOLFO_MAX_DISTINCT_ROWS
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.distinct_rows = int(distinct_rows)

        tok_f, lang_f, wiki_f, n_rows = self._ensure_shard0()
        assert self.distinct_rows <= n_rows
        self.tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n_rows, CTX + 1))
        l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n_rows,))
        w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n_rows,))
        self.lang_ids = np.array(l_mm[: self.distinct_rows], copy=True)
        self.is_wiki = np.array(w_mm[: self.distinct_rows], copy=True).astype(bool)

    def _ensure_shard0(self) -> tuple[Path, Path, Path, int]:
        meta_f = self.cache_dir / "shard_0.json"
        tok_f = self.cache_dir / "shard_0_tokens.uint16"
        lang_f = self.cache_dir / "shard_0_lang.int8"
        wiki_f = self.cache_dir / "shard_0_wiki.uint8"
        if meta_f.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            return tok_f, lang_f, wiki_f, int(meta["num_rows"])

        fname = "data/train-00000-of-00004.parquet"
        p_path = hf_hub_download(DATASET, fname, repo_type="dataset", revision=REVISION)
        pf = pq.ParquetFile(p_path)
        avail = set(pf.schema_arrow.names)
        cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
        tbl = pq.read_table(p_path, columns=cols)
        n = tbl.num_rows

        toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(n, CTX + 1).astype(np.uint16)
        lids = np.zeros(n, dtype=np.int8)
        if "lang" in cols:
            for idx, lval in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
                lids[idx] = LANG_MAP.get(str(lval).lower()[:2], 0)
        wiki = np.zeros(n, dtype=np.uint8)
        if "source" in cols:
            for idx, sval in enumerate(tbl.column("source").combine_chunks().to_pylist()):
                if "wiki" in str(sval).lower():
                    wiki[idx] = 1

        for arr, dst in ((toks, tok_f), (lids, lang_f), (wiki, wiki_f)):
            tmp = dst.with_suffix(".tmp")
            arr.tofile(tmp)
            os.replace(tmp, dst)
        meta_f.write_text(json.dumps({"shard": 0, "num_rows": n}) + "\n", encoding="utf-8")
        return tok_f, lang_f, wiki_f, n

    def slice_indices(self, start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int64) % self.distinct_rows


def build_row_weights(
    lang_ids: np.ndarray,
    is_wiki: np.ndarray,
    lang_alpha: float = 0.0,
    byte_lang_beta: float = 0.0,
    wiki_boost: float = 1.0,
) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw[lang_ids]
    if wiki_boost != 1.0:
        rw = rw * np.where(is_wiki, np.float32(wiki_boost), np.float32(1.0))
    rw = rw / np.float32(max(float(rw.mean()), 1e-12))
    return rw.astype(np.float32)


def epoch_dropout_schedule(step: int, total_steps: int, cd_prog: float, max_epochs: float) -> tuple[float, float]:
    """Dropout acoplado a época (ep1 -> ep2 -> cooldown) para eliminar sobreajuste en tablas hash y residuales."""
    frac = float(step) / max(1.0, float(total_steps))
    ep1_end = min(1.0, 1.0 / max(max_epochs, 1.0))
    if cd_prog > 0.0:
        # Enfría progresivamente el dropout en cooldown (0.12 -> 0.02 en tablas; 0.035 -> 0.0 en residual)
        lex_p = 0.12 * (1.0 - cd_prog) + 0.02 * cd_prog
        res_p = 0.035 * (1.0 - cd_prog)
    elif frac < ep1_end:
        lex_p = 0.08
        res_p = 0.02
    else:
        lex_p = 0.12
        res_p = 0.035
    return lex_p, res_p


def preset_config_v11(preset: str) -> tuple[Sub1V11Config, dict[str, object]]:
    """Presets V11: corrida completa 3e17 + pareja controlada de sondas 6% (Control Global vs V11 Híbrido+mHC+EngramLogit)."""
    base_opt: dict[str, object] = dict(
        batch=100,
        muon_lr=0.017,
        emb_lr=0.008,
        pairs_lr=0.007,
        head_lr=0.0018,
        scalar_lr=0.007,
        router_lr=0.0025,
        muon_wd=0.025,
        emb_wd=0.0,
        pairs_wd=0.03,
        head_wd=0.1,
        normuon_beta2=0.95,
        normuon_power=0.25,
        cautious_wd=True,
        ademamix_alpha=3.0,
        ademamix_beta3=0.995,
        ademamix_t_warmup=1500,
        warmup_steps=30,
        momentum_ramp=400,
        decay_frac=0.40,
        decay_shape="sqrt",
        lr_floor=0.005,
        ns_trunk=5,
        ns_experts=3,
        ema_slow=0.0015,
        ema_fast=0.0030,
        router_gamma=0.005,
        max_epochs=1.50,
    )

    if preset == "V11_attnres_21L_d512":
        # 21L x d=512 (3 capas más profundo que #1!), 15x SWA-128 + 6x Global, Moonshot Block-AttnRes (S=4),
        # MoE-128x160 top-6 + shared=512 gated, lex_v6 + MorphEmbed-48 + ROSA-0(16g)/ROSA-2(8g) + 5x Engram +
        # PLE-48 + Direct Engram-to-Logits(64) + Inducción j+1 + Post-hoc Dual EMA (0.0012 / 0.0025).
        # 1.53 épocas exactas (765.0M tok, filas_repetidas = 265.000) <= 2.950e17 FLOPs estrictos!
        cfg = Sub1V11Config(
            hidden_size=512,
            num_hidden_layers=21,
            intermediate_size=1536,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=64,
            swa_window=128,
            global_attn_layers=[2, 6, 10, 14, 17, 20],
            mhc_streams=1,
            attnres_block_size=4,
            canon_conv_kernel=8,
            num_experts=128,
            experts_per_token=6,
            moe_expert_dim=160,
            moe_shared_dim=512,
            moe_shared_gated=True,
            moe_layers=list(range(21)),
            lex_v6_tables=10,
            lex_v6_buckets=262144,
            lex_v6_dim=96,
            morph_dim=48,
            rosa_layer0=True,
            rosa_mid_layer=10,
            engram_enabled=True,
            engram_layers=[3, 8, 13, 18],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=48,
            engram_logit_dim=64,
            engram_logit_buckets=131071,
            engram_logit_table_dim=16,
            pointer_heads=4,
            pointer_dim=32,
            pointer_mid_layer=10,
            pointer_induction_head=True,
            canon_suffix_branch=True,
        )
        opt = dict(base_opt)
        opt["batch"] = 100
        opt["ema_slow"] = 0.0012
        opt["ema_fast"] = 0.0025
        opt["max_epochs"] = 1.53
        return cfg, opt

    if preset == "P11_attnres_v11":
        # Sonda controlada 6.78% (2.00e16 FLOPs exactos, 105k filas) con Block-AttnRes (S=3) + 13L Híbrido (9x SWA + 4x Global)
        cfg = Sub1V11Config(
            hidden_size=320,
            num_hidden_layers=13,
            intermediate_size=960,
            num_attention_heads=5,
            num_key_value_heads=1,
            head_dim=64,
            swa_window=128,
            global_attn_layers=[2, 5, 9, 12],
            mhc_streams=1,
            attnres_block_size=3,
            canon_conv_kernel=8,
            num_experts=128,
            experts_per_token=6,
            moe_expert_dim=96,
            moe_shared_dim=320,
            moe_shared_gated=True,
            moe_layers=list(range(13)),
            lex_v6_tables=10,
            lex_v6_buckets=65521,
            lex_v6_dim=64,
            morph_dim=32,
            rosa_layer0=True,
            rosa_mid_layer=6,
            engram_enabled=True,
            engram_layers=[2, 6, 10],
            engram_post_backbone=True,
            engram_dim=16,
            engram_buckets_2g=16381,
            engram_buckets_3g=32749,
            engram_buckets_4g=32719,
            engram_buckets_skip=16369,
            engram_raw_2g=16363,
            engram_raw_3g=32717,
            ple_dim=32,
            engram_logit_dim=48,
            engram_logit_buckets=32749,
            engram_logit_table_dim=16,
            pointer_heads=4,
            pointer_dim=32,
            pointer_mid_layer=6,
            pointer_induction_head=True,
            canon_suffix_branch=True,
        )
        opt = dict(base_opt)
        opt["batch"] = 50
        opt["ademamix_t_warmup"] = 900
        opt["max_epochs"] = 1.65
        return cfg, opt

    if preset == "V11_hybrid_20L_d512":
        # 20L x d=512, Q=384/KV=128 (GQA 6/2), 14x SWA-128 + 6x Global, mHC-4, MoE-128x160 top-6 + shared=512 gated,
        # lex_v6 + MorphEmbed-48 + ROSA-0(16g)/ROSA-2(8g) + 5x Engram + PLE-48 + Engram-to-Logits(64) + Inducción j+1
        # 1.50 épocas exactas (750.0M tok, filas_repetidas = 250.000) <= 2.950e17 FLOPs estrictos!
        cfg = Sub1V11Config(
            hidden_size=512,
            num_hidden_layers=20,
            intermediate_size=1536,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=64,
            swa_window=128,
            global_attn_layers=[2, 5, 9, 13, 16, 19],
            mhc_streams=4,
            mhc_sinkhorn_iters=5,
            canon_conv_kernel=8,
            num_experts=128,
            experts_per_token=6,
            moe_expert_dim=160,
            moe_shared_dim=512,
            moe_shared_gated=True,
            moe_layers=list(range(20)),
            lex_v6_tables=10,
            lex_v6_buckets=262144,
            lex_v6_dim=96,
            morph_dim=48,
            rosa_layer0=True,
            rosa_mid_layer=10,
            engram_enabled=True,
            engram_layers=[3, 8, 13, 18],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=48,
            engram_logit_dim=64,
            engram_logit_buckets=131071,
            engram_logit_table_dim=16,
            pointer_heads=4,
            pointer_dim=32,
            pointer_mid_layer=9,
            pointer_induction_head=True,
            canon_suffix_branch=True,
        )
        opt = dict(base_opt)
        opt["batch"] = 100  # 7650 pasos exactos = 765.0M tok (1.53 épocas de 500k -> ~2.928e17 STRICT)
        opt["ema_slow"] = 0.0012
        opt["ema_fast"] = 0.0025
        opt["max_epochs"] = 1.53
        return cfg, opt

    if preset == "P11_hybrid_v11":
        # Sonda controlada ~6.7% (2.0e16 FLOPs, 120k filas distintas x 1.50 ep = 180M tok):
        # TODAS las innovaciones V11 (12L híbrido 8xSWA-128 + 4xGlobal, mHC-4, MoE-128x96 top-6, Engram-to-Logits 48)
        cfg = Sub1V11Config(
            hidden_size=320,
            num_hidden_layers=12,
            intermediate_size=960,
            num_attention_heads=5,
            num_key_value_heads=1,
            head_dim=64,
            swa_window=128,
            global_attn_layers=[2, 5, 8, 11],
            mhc_streams=4,
            mhc_sinkhorn_iters=5,
            canon_conv_kernel=8,
            num_experts=128,
            experts_per_token=6,
            moe_expert_dim=96,
            moe_shared_dim=320,
            moe_shared_gated=True,
            moe_layers=list(range(12)),
            lex_v6_tables=10,
            lex_v6_buckets=65521,
            lex_v6_dim=64,
            morph_dim=32,
            rosa_layer0=True,
            rosa_mid_layer=6,
            engram_enabled=True,
            engram_layers=[2, 6, 10],
            engram_post_backbone=True,
            engram_dim=16,
            engram_buckets_2g=16381,
            engram_buckets_3g=32749,
            engram_buckets_4g=32719,
            engram_buckets_skip=16369,
            engram_raw_2g=16363,
            engram_raw_3g=32717,
            ple_dim=32,
            engram_logit_dim=48,
            engram_logit_buckets=32749,
            engram_logit_table_dim=16,
            pointer_heads=4,
            pointer_dim=32,
            pointer_mid_layer=5,
            pointer_induction_head=True,
            canon_suffix_branch=True,
        )
        opt = dict(base_opt)
        opt["batch"] = 50   # ~3084-3448 pasos sobre 105k filas distintas (~1.47-1.64 ep, IsoFLOP exacto 2.0e16)
        opt["ademamix_t_warmup"] = 900
        opt["max_epochs"] = 1.65
        return cfg, opt

    if preset == "P11_control_std":
        # Control exacto IsoFLOP (~2.0e16 FLOPs, 120k filas x 1.50 ep = 180M tok) SIN innovaciones V11:
        # 10L todo Global, residual estándar (mhc_streams=1), MoE-64x192 top-3, SIN Engram-to-Logits, SIN inducción j+1
        cfg = Sub1V11Config(
            hidden_size=320,
            num_hidden_layers=10,
            intermediate_size=960,
            num_attention_heads=5,
            num_key_value_heads=1,
            head_dim=64,
            swa_window=0,
            global_attn_layers=list(range(10)),
            mhc_streams=1,
            canon_conv_kernel=8,
            num_experts=64,
            experts_per_token=3,
            moe_expert_dim=192,
            moe_shared_dim=384,
            moe_shared_gated=True,
            moe_layers=list(range(10)),
            lex_v6_tables=10,
            lex_v6_buckets=65521,
            lex_v6_dim=64,
            morph_dim=32,
            rosa_layer0=True,
            rosa_mid_layer=5,
            engram_enabled=True,
            engram_layers=[2, 5, 8],
            engram_post_backbone=True,
            engram_dim=16,
            engram_buckets_2g=16381,
            engram_buckets_3g=32749,
            engram_buckets_4g=32719,
            engram_buckets_skip=16369,
            engram_raw_2g=16363,
            engram_raw_3g=32717,
            ple_dim=32,
            engram_logit_dim=0,
            pointer_heads=4,
            pointer_dim=32,
            pointer_mid_layer=4,
            pointer_induction_head=False,
            canon_suffix_branch=True,
        )
        opt = dict(base_opt)
        opt["batch"] = 50   # ~3084-3448 pasos sobre 105k filas distintas (~1.47-1.64 ep, IsoFLOP exacto 2.0e16)
        opt["ademamix_t_warmup"] = 900
        opt["max_epochs"] = 1.65
        return cfg, opt

    raise ValueError(f"Preset V11 desconocido: {preset}")


def save_v11_hf(
    model: Sub1V11ForCausalLM,
    out_dir: Path,
    tok_path: Path,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Sub1V11Config.from_dict(model.cfg.to_dict())
    cfg.auto_map = {
        "AutoConfig": "configuration_v11.Sub1V11Config",
        "AutoModelForCausalLM": "modeling_v11.Sub1V11ForCausalLM",
    }
    export_model = Sub1V11ForCausalLM(cfg)
    if state_dict_override is not None:
        export_model.load_state_dict(state_dict_override, strict=True)
    else:
        clean_sd = {
            k.replace("._orig_mod.", "."): v.detach().cpu()
            for k, v in model.state_dict().items()
        }
        export_model.load_state_dict(clean_sd, strict=True)

    export_model.to(torch.bfloat16)
    export_model.save_pretrained(out_dir, safe_serialization=True)
    shutil.copyfile(THIS_DIR / "configuration_v11.py", out_dir / "configuration_v11.py")
    shutil.copyfile(THIS_DIR / "modeling_v11.py", out_dir / "modeling_v11.py")

    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in model.state_dict().items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrenamiento estricto <= 500k Sub1-V11 para Minigolfo")
    ap.add_argument(
        "--preset",
        default="V11_attnres_21L_d512",
        choices=["V11_attnres_21L_d512", "V11_hybrid_20L_d512", "P11_attnres_v11", "P11_hybrid_v11", "P11_control_std"],
    )
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / "sub1_work" / "shard_cache")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT_DIR.parent / "parametro-golfo" / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json",
    )
    ap.add_argument("--budget-frac", type=float, default=1.0)
    ap.add_argument("--distinct-rows", type=int, default=None)
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--microbatch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--no-domain-anneal", action="store_true")
    ap.add_argument("--no-router-lang-weight", action="store_true")
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--save-extra-ck100", action="store_true", help="Guarda ck_100_fast y ck_100_raw para Post-hoc EMA")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok_path = ensure_tokenizer(args.tokenizer)
    canon_map, suf3_map, pre3_map, suf4_map = build_lex_maps_utf8(tok_path)

    cfg, opt_kw = preset_config_v11(args.preset)
    batch = int(args.batch if args.batch is not None else opt_kw.pop("batch"))
    opt_kw.pop("batch", None)
    ema_slow = float(opt_kw.pop("ema_slow", 0.0015))
    ema_fast = float(opt_kw.pop("ema_fast", 0.0030))
    router_gamma = float(opt_kw.pop("router_gamma", 0.005))
    max_epochs = float(opt_kw.pop("max_epochs", 1.50))

    microbatch = int(args.microbatch if args.microbatch is not None else batch)
    assert batch % microbatch == 0
    if args.muon_lr is not None:
        opt_kw["muon_lr"] = args.muon_lr

    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    model = Sub1V11ForCausalLM(cfg).to(device)
    model.set_lex_maps(canon_map, suf3_map, pre3_map, suf4_map)
    opt = NorMuonV4V11Optimizer(model, batch=batch, **opt_kw)

    muon_step_flops = opt.muon_step_flops()
    distinct_rows = (
        int(args.distinct_rows)
        if args.distinct_rows is not None
        else min(MINIGOLFO_MAX_DISTINCT_ROWS, max(batch, int(round(MINIGOLFO_MAX_DISTINCT_ROWS * args.budget_frac))))
    )
    assert 1 <= distinct_rows <= MINIGOLFO_MAX_DISTINCT_ROWS

    strict_cap = int(round(2.950e17 * min(1.0, float(args.budget_frac))))
    max_steps, _ = max_steps_within_budget_v11(
        model=model,
        batch=batch,
        ctx=CTX,
        muon_step_flops=muon_step_flops,
        budget=strict_cap,
        max_distinct_rows=distinct_rows,
        max_epochs=max_epochs,
    )
    total_steps = int(args.pasos) if args.pasos is not None else max_steps
    assert total_steps <= max_steps, f"Pasos ({total_steps}) exceden límite estricto ({max_steps})"

    total_rows = total_steps * batch
    run_report = audit_flops_v11(
        model,
        tokens=total_rows * CTX,
        steps=total_steps,
        muon_step_flops=muon_step_flops,
        ctx=CTX,
        distinct_rows=distinct_rows,
    )
    assert run_report["within_3e17_strict"], f"Presupuesto estricto superado: {run_report['flops_total_strict']:.3e}"
    assert run_report["cumple_500k_estricto"], "Excede regla 500k filas distintas!"

    is_probe = (args.pasos is not None) or (args.budget_frac < 0.99)
    print(
        f"[Sub1-V11 {args.preset}] L={cfg.num_hidden_layers} (G={run_report['n_global_layers']}/SWA={run_report['n_swa_layers']}) "
        f"d={cfg.hidden_size} mHC={cfg.mhc_streams} MoE={cfg.num_experts}x{cfg.experts_per_token}(e={cfg.moe_expert_dim},s={cfg.moe_shared_dim}) "
        f"EngramLogit={cfg.engram_logit_dim} IndHead={cfg.pointer_induction_head} | "
        f"tot={run_report['parametros_totales']:,} act={run_report['parametros_activos']:,} | "
        f"steps={total_steps} B={batch} ({run_report['tokens']/1e6:.1f}M tok, dist={run_report['filas_distintas']:,}, rep={run_report['filas_repetidas']:,}) | "
        f"6ND={run_report['flops_6nd']:.3e} PR27={run_report['flops_model_causal_pr27']:.3e} "
        f"MUON={run_report['flops_muon']:.3e} STRICT={run_report['flops_total_strict']:.3e} <= 3.000e17",
        flush=True,
    )

    if args.synthetic_smoke:
        rng = np.random.default_rng(args.seed)
        syn_rows = rng.integers(2, VOCAB, size=(distinct_rows, CTX + 1), dtype=np.int64)
        syn_rows[:, 0] = 1
        data_src = None
        rw_p1 = rw_p2 = rw_p3 = rw_router = None
    else:
        data_src = SingleShard500k(args.cache_dir, distinct_rows=distinct_rows)
        syn_rows = None
        if args.no_domain_anneal:
            rw_p1 = rw_p2 = rw_p3 = None
        else:
            rw_p1 = build_row_weights(data_src.lang_ids, data_src.is_wiki, 0.40, 0.35, 1.30)
            rw_p2 = build_row_weights(data_src.lang_ids, data_src.is_wiki, 0.65, 0.55, 1.85)
            rw_p3 = build_row_weights(data_src.lang_ids, data_src.is_wiki, 0.85, 0.70, 2.65)
        rw_router = (
            None
            if args.no_router_lang_weight
            else build_row_weights(data_src.lang_ids, data_src.is_wiki, 1.0, 0.65, 1.0)
        )

    ema = None if args.no_ema else DualWeightEMA(model, slow_alpha=ema_slow, fast_alpha=ema_fast)
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)

    start_step = 0
    elapsed = 0.0
    resume_path = out / "resume.pt"
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        assert ckpt["total_steps"] == total_steps and ckpt["preset"] == args.preset
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["opt"])
        if ema is not None and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt["step"])
        elapsed = float(ckpt["elapsed"])

    model._ensure_buffers(CTX, device)
    if use_cuda and not args.no_compile:
        torch._dynamo.config.cache_size_limit = 128
        Sub1V11Block.forward = torch.compile(Sub1V11Block.forward)  # type: ignore[method-assign]
        EngramV11Module.forward = torch.compile(EngramV11Module.forward)  # type: ignore[method-assign]
        model._suffix_branches = torch.compile(model._suffix_branches)  # type: ignore[method-assign]
        model._pointer_mix = torch.compile(model._pointer_mix)  # type: ignore[method-assign]
        model._compute_loss = torch.compile(model._compute_loss)  # type: ignore[method-assign]

    cuts = (
        {total_steps: 100}
        if is_probe
        else {max(1, round(total_steps * f)): round(f * 100) for f in CHECKPOINTS}
    )
    bias_freeze_step = int(round(total_steps * 0.90))
    log_every = 100 if total_steps >= 4000 else 50
    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    win_steps = 0
    z_scale_t = torch.ones((), device=device, dtype=torch.float32)
    lex_p_buf = torch.zeros((), device=device, dtype=torch.float32)
    res_p_buf = torch.zeros((), device=device, dtype=torch.float32)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with open(out / "log.jsonl", "a", encoding="utf-8") as log_f:
        for step in range(start_step, total_steps):
            s_idx = step * batch
            e_idx = s_idx + batch
            if syn_rows is not None:
                row_idx = np.arange(s_idx, e_idx, dtype=np.int64) % distinct_rows
                batch_np = syn_rows[row_idx]
            else:
                assert data_src is not None
                row_idx = data_src.slice_indices(s_idx, e_idx)
                batch_np = np.asarray(data_src.tok_mm[row_idx], dtype=np.int64)
            batch_t = torch.from_numpy(batch_np)

            _, cd_prog = opt.schedule_progress(step, total_steps)
            z_scale = 1.0 - cd_prog
            z_scale_t.fill_(z_scale)

            if args.no_dropout:
                lex_p, res_p = 0.0, 0.0
                lex_p_t = res_p_t = None
            else:
                lex_p, res_p = epoch_dropout_schedule(step, total_steps, cd_prog, max_epochs)
                lex_p_buf.fill_(lex_p)
                res_p_buf.fill_(res_p)
                lex_p_t, res_p_t = lex_p_buf, res_p_buf

            if rw_p1 is not None and rw_p2 is not None and rw_p3 is not None:
                frac = float(step + 1) / float(total_steps)
                if cd_prog > 0.0:
                    blend = math.sqrt(cd_prog)
                    rw_np = ((1.0 - blend) * rw_p2[row_idx] + blend * rw_p3[row_idx]).astype(np.float32)
                elif frac < 0.40:
                    r1 = min(1.0, frac / 0.20)
                    rw_np = ((1.0 - r1) + r1 * rw_p1[row_idx]).astype(np.float32)
                else:
                    r2 = min(1.0, (frac - 0.40) / 0.20)
                    rw_np = ((1.0 - r2) * rw_p1[row_idx] + r2 * rw_p2[row_idx]).astype(np.float32)
                rw_t = torch.from_numpy(rw_np)
            else:
                rw_t = None

            rrw_t = torch.from_numpy(rw_router[row_idx].copy()) if rw_router is not None else None

            opt.zero_grad(set_to_none=True)
            n_chunks = batch // microbatch
            for c_i in range(n_chunks):
                lo = c_i * microbatch
                hi = lo + microbatch
                chunk = batch_t[lo:hi].to(device, non_blocking=use_cuda)
                rw_c = rw_t[lo:hi].to(device, non_blocking=use_cuda) if rw_t is not None else None
                rrw_c = rrw_t[lo:hi].to(device, non_blocking=use_cuda) if rrw_t is not None else None
                amp_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_cuda
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    loss = model.objective(
                        chunk[:, :-1],
                        chunk[:, 1:],
                        row_weights=rw_c,
                        router_row_weights=rrw_c,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        lex_drop_p=lex_p_t,
                        resid_drop_p=res_p_t,
                    )
                (loss * (len(chunk) / batch)).backward()
                window += loss.detach() * (len(chunk) / batch)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            cur_lr = opt.step(step, total_steps)
            if cfg.num_experts > 0 and step < bias_freeze_step:
                model.update_moe_biases(gamma=router_gamma)

            done = step + 1
            win_steps += 1
            if ema is not None:
                ema.update(model, done)

            if done % log_every == 0 or done == total_steps:
                mean_loss = (window / win_steps).item()
                if not math.isfinite(mean_loss):
                    raise RuntimeError(f"Pérdida no finita en paso {done}: {mean_loss}")
                tps = win_steps * batch * CTX / max(time.time() - mark, 1e-6)
                rec = {
                    "paso": done,
                    "tokens": done * batch * CTX,
                    "perdida": round(mean_loss, 4),
                    "lr": round(cur_lr, 7),
                    "lex_p": round(lex_p, 3),
                    "res_p": round(res_p, 3),
                    "tokens_por_s": round(tps),
                }
                print(json.dumps(rec), file=log_f, flush=True)
                print(rec, flush=True)
                window.zero_()
                win_steps = 0
                mark = time.time()

            if done in cuts:
                export_sd = ema.export_state_dict(model, "slow") if ema is not None else None
                save_v11_hf(model, out / f"ck_{cuts[done]:03d}", tok_path, state_dict_override=export_sd)
                if cuts[done] == 100 and args.save_extra_ck100 and ema is not None:
                    save_v11_hf(model, out / "ck_100_fast", tok_path, state_dict_override=ema.export_state_dict(model, "fast"))
                    save_v11_hf(model, out / "ck_100_raw", tok_path, state_dict_override=None)
                print(f"checkpoint {cuts[done]:03d} ({done * batch * CTX:,} tok)", flush=True)

            # Solo 2 guardados atómicos de resume.pt (al 35% y 70%) para proteger Spot sin frenar disco
            if (not is_probe) and (done in (round(total_steps * 0.35), round(total_steps * 0.70))):
                tmp_resume = out / "resume.pt.tmp"
                torch.save(
                    {
                        "preset": args.preset,
                        "step": done,
                        "total_steps": total_steps,
                        "elapsed": elapsed + time.time() - t0,
                        "model": clean_state_dict(model),
                        "opt": opt.state_dict(),
                        **({"ema": ema.state_dict()} if ema is not None else {}),
                    },
                    tmp_resume,
                )
                os.replace(tmp_resume, resume_path)
                print(f"resume.pt guardado en paso {done}/{total_steps}", flush=True)

    total_sec = elapsed + time.time() - t0
    vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if use_cuda else 0.0
    summary = {
        "etapa": "minigolfo",
        "parcial": is_probe,
        "preset": args.preset,
        "semilla": args.seed,
        "batch": batch,
        "microbatch": microbatch,
        "steps": total_steps,
        "ema": ema is not None,
        "ema_scales": [ema_slow, ema_fast] if ema is not None else None,
        "domain_anneal": not args.no_domain_anneal,
        "router_lang_weight": not args.no_router_lang_weight,
        "epoch_dropout": not args.no_dropout,
        **run_report,
        "gpu": torch.cuda.get_device_name(device) if use_cuda else "CPU",
        "segundos": round(total_sec),
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round(run_report["tokens"] / max(total_sec, 1e-6)),
        "vram_max_gb": vram_gb,
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
