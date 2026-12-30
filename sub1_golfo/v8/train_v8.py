#!/usr/bin/env python3
"""Entrenamiento reproducible IsoFLOP multi-shard y exportación HF autocontenida para Sub1-V8."""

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

from sub1_golfo.v8.configuration_v8 import Sub1V8Config
from sub1_golfo.v8.flops_v8 import MINIGOLFO_FLOPS_BUDGET, audit_flops_v8, max_steps_within_budget_v8
from sub1_golfo.v8.modeling_v8 import Sub1V8ForCausalLM
from sub1_golfo.v8.optim_v8 import NorMuonV4Optimizer, WeightEMA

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

# Distribuciones conocidas del dataset oficial (70/10/10/10) frente a pesos del examen (40/20/20/20)
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
# Bytes medios por token aproximados por lengua en spanislm-16k-baseline (propiedad del tokenizador)
LANG_R = {"es": 4.18, "ca": 3.74, "gl": 3.72, "eu": 3.31}
LANG_MAP = {"es": 0, "ca": 1, "gl": 2, "eu": 3}


def ensure_tokenizer(tok_path: Path) -> Path:
    if not tok_path.exists():
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    digest = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    assert digest == TOKENIZER_SHA256, f"SHA-256 inesperado en {tok_path}: {digest}"
    return tok_path


def build_canon_map(tok_path: Path, vocab_size: int = VOCAB) -> torch.Tensor:
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    inv = {int(v): k for k, v in vocab.items()}
    added = {int(a["id"]): a["content"] for a in data.get("added_tokens", [])}
    inv.update(added)

    seen: dict[str, int] = {}
    mapping = torch.arange(vocab_size, dtype=torch.int32)
    for tid in range(vocab_size):
        if tid in (0, 1):
            mapping[tid] = tid
            continue
        piece = inv.get(tid, f"<unk_{tid}>")
        normed = unicodedata.normalize("NFKC", piece)
        stripped = normed.lstrip("Ġ▁ ").lower()
        key = stripped if stripped else normed.lower()
        if key not in seen:
            seen[key] = tid
        mapping[tid] = seen[key]
    return mapping


class MultiShardPrefix:
    """Lector secuencial estricto sin barajar sobre los shards 0..3 de parametro-golfo-train."""

    def __init__(self, cache_dir: Path, max_rows: int) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_rows = int(max_rows)
        n_shards = (self.max_rows + 499_999) // 500_000
        assert 1 <= n_shards <= 4, f"max_rows={max_rows} excede los 2M bloques del dataset oficial"

        self.segs: list[tuple[np.memmap, int, int]] = []
        lids_all: list[np.ndarray] = []
        wiki_all: list[np.ndarray] = []
        g_start = 0
        rem = self.max_rows

        for s in range(n_shards):
            tok_f, lang_f, wiki_f, n_rows = self._ensure_shard(s)
            take = min(rem, n_rows)
            tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n_rows, CTX + 1))
            l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n_rows,))
            w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n_rows,))
            self.segs.append((tok_mm, g_start, take))
            lids_all.append(np.array(l_mm[:take], copy=True))
            wiki_all.append(np.array(w_mm[:take], copy=True))
            g_start += take
            rem -= take

        assert rem == 0, f"Faltaron {rem} filas al abrir prefijo de {max_rows}"
        self.lang_ids = np.concatenate(lids_all, axis=0)
        self.is_wiki = np.concatenate(wiki_all, axis=0).astype(bool)

    def _ensure_shard(self, s: int) -> tuple[Path, Path, Path, int]:
        meta_f = self.cache_dir / f"shard_{s}.json"
        tok_f = self.cache_dir / f"shard_{s}_tokens.uint16"
        lang_f = self.cache_dir / f"shard_{s}_lang.int8"
        wiki_f = self.cache_dir / f"shard_{s}_wiki.uint8"
        if meta_f.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            return tok_f, lang_f, wiki_f, int(meta["num_rows"])

        fname = f"data/train-{s:05d}-of-00004.parquet"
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

        tok_tmp = tok_f.with_suffix(".tmp")
        lang_tmp = lang_f.with_suffix(".tmp")
        wiki_tmp = wiki_f.with_suffix(".tmp")
        toks.tofile(tok_tmp)
        lids.tofile(lang_tmp)
        wiki.tofile(wiki_tmp)
        os.replace(tok_tmp, tok_f)
        os.replace(lang_tmp, lang_f)
        os.replace(wiki_tmp, wiki_f)
        meta_f.write_text(json.dumps({"shard": s, "num_rows": n}) + "\n", encoding="utf-8")
        return tok_f, lang_f, wiki_f, n

    def slice_tokens(self, start: int, end: int) -> np.ndarray:
        chunks = []
        for mm, g0, length in self.segs:
            g1 = g0 + length
            lo = max(start, g0)
            hi = min(end, g1)
            if lo < hi:
                chunks.append(np.asarray(mm[lo - g0 : hi - g0], dtype=np.int64))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)


def build_row_weights(
    lang_ids: np.ndarray,
    is_wiki: np.ndarray,
    lang_alpha: float = 0.0,
    byte_lang_beta: float = 0.0,
    wiki_boost: float = 1.0,
) -> np.ndarray | None:
    if lang_alpha == 0.0 and byte_lang_beta == 0.0 and wiki_boost == 1.0:
        return None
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
    # Normalización global insesgada (media exacta = 1.0 sobre todo el prefijo)
    rw = rw / np.float32(max(float(rw.mean()), 1e-12))
    return rw.astype(np.float32)


def preset_config_v8(preset: str) -> tuple[Sub1V8Config, dict[str, object]]:
    """Tres puntos limpios de la curva IsoFLOP (1.0B / 1.25B / 1.55B tokens bajo <= 2.98e17 estrictos)."""
    base_opt: dict[str, object] = dict(
        batch=64,
        muon_lr=0.016,
        emb_lr=0.009,
        pairs_lr=0.008,
        head_lr=0.0018,
        scalar_lr=0.008,
        router_lr=0.0025,
        muon_wd=0.02,
        emb_wd=0.0,
        pairs_wd=0.0,
        head_wd=0.1,
        normuon_beta2=0.95,
        normuon_power=0.25,
        cautious_wd=True,
        warmup_steps=30,
        momentum_ramp=400,
        decay_frac=0.40,
        decay_shape="sqrt",
        lr_floor=0.02,
        ns_trunk=5,
        ns_experts=3,
        ema_alpha=0.0025,
        router_gamma=0.005,
        target_tokens=1_000_000_000,
    )

    if preset == "V8_A_d512_1000m":
        # 12L x d=512, GQA 8/4, 12/12 MoE-24 top-2 (shared=512, exp=512) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        cfg = Sub1V8Config(
            hidden_size=512,
            num_hidden_layers=12,
            intermediate_size=1536,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=64,
            num_experts=24,
            experts_per_token=2,
            moe_expert_dim=512,
            moe_shared_dim=512,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 64
        opt["target_tokens"] = 960_000_000  # ajustado por max_steps_within_budget_v8 <= 3.000e17
        return cfg, opt

    if preset == "V8_B_d448_1250m":
        # 12L x d=448, GQA 7/1 (dh=64), 12/12 MoE-32 top-2 (shared=448, exp=448) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        cfg = Sub1V8Config(
            hidden_size=448,
            num_hidden_layers=12,
            intermediate_size=1344,
            num_attention_heads=7,
            num_key_value_heads=1,
            head_dim=64,
            num_experts=32,
            experts_per_token=2,
            moe_expert_dim=448,
            moe_shared_dim=448,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 64
        opt["target_tokens"] = 1_250_000_000
        return cfg, opt

    if preset == "V8_C_d384_1550m":
        # 12L x d=384, GQA 6/2 (dh=64), 12/12 MoE-32 top-2 (shared=384, exp=384) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        cfg = Sub1V8Config(
            hidden_size=384,
            num_hidden_layers=12,
            intermediate_size=1152,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=32,
            experts_per_token=2,
            moe_expert_dim=384,
            moe_shared_dim=384,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 80
        opt["target_tokens"] = 1_600_000_000
        return cfg, opt

    if preset == "V8_D_d512_moe32_950m":
        # 12L x d=512, GQA 8/2, 12/12 MoE-32 top-2 (shared=448, exp=448) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        cfg = Sub1V8Config(
            hidden_size=512,
            num_hidden_layers=12,
            intermediate_size=1344,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=32,
            experts_per_token=2,
            moe_expert_dim=448,
            moe_shared_dim=448,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 64
        opt["target_tokens"] = 1_000_000_000
        return cfg, opt

    if preset == "V8_E_d320_2000m":
        # 12L x d=320, GQA 5/1 (dh=64), 12/12 MoE-48 top-2 (shared=384, exp=352) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        # Consume los ~2.000M tokens completos (shards 0..3) dentro de 2.975e17 FLOPs estrictos!
        cfg = Sub1V8Config(
            hidden_size=320,
            num_hidden_layers=12,
            intermediate_size=1088,
            num_attention_heads=5,
            num_key_value_heads=1,
            head_dim=64,
            num_experts=48,
            experts_per_token=2,
            moe_expert_dim=352,
            moe_shared_dim=384,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 100
        opt["muon_lr"] = 0.018
        opt["target_tokens"] = 2_000_000_000
        return cfg, opt

    if preset == "V8_F1_d320_1950m":
        # 12L x d=320, GQA 5/1 (dh=64), 12/12 MoE-48 top-2 (shared=448, exp=448) + 4-depth Engram + PLE=32 + lex_v3 + ROSA + 9 ramas
        # Llena el 99.17% del presupuesto estricto (2.975e17) y 97.7% del dataset oficial (1.953B tokens) con dims múltiplos de 64.
        cfg = Sub1V8Config(
            hidden_size=320,
            num_hidden_layers=12,
            intermediate_size=1344,
            num_attention_heads=5,
            num_key_value_heads=1,
            head_dim=64,
            num_experts=48,
            experts_per_token=2,
            moe_expert_dim=448,
            moe_shared_dim=448,
            moe_layers=list(range(12)),
            engram_enabled=True,
            engram_layers=[1, 5, 9],
            engram_post_backbone=True,
            engram_dim=24,
            ple_dim=32,
            pointer_heads=2,
            pointer_dim=64,
        )
        opt = dict(base_opt)
        opt["batch"] = 100
        opt["muon_lr"] = 0.018
        opt["target_tokens"] = 1_953_400_000
        return cfg, opt

    raise ValueError(f"Preset V8 desconocido: {preset}")


def save_v8_hf(
    model: Sub1V8ForCausalLM,
    out_dir: Path,
    tok_path: Path,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Sub1V8Config.from_dict(model.cfg.to_dict())
    cfg.auto_map = {
        "AutoConfig": "configuration_v8.Sub1V8Config",
        "AutoModelForCausalLM": "modeling_v8.Sub1V8ForCausalLM",
    }
    export_model = Sub1V8ForCausalLM(cfg)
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
    shutil.copyfile(THIS_DIR / "configuration_v8.py", out_dir / "configuration_v8.py")
    shutil.copyfile(THIS_DIR / "modeling_v8.py", out_dir / "modeling_v8.py")

    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in model.state_dict().items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrenamiento IsoFLOP Sub1-V8 para Minigolfo")
    ap.add_argument(
        "--preset",
        default="V8_A_d512_1000m",
        choices=[
            "V8_A_d512_1000m", "V8_B_d448_1250m", "V8_C_d384_1550m",
            "V8_D_d512_moe32_950m", "V8_E_d320_2000m", "V8_F1_d320_1950m",
        ],
    )
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / "sub1_work" / "shard_cache")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT_DIR.parent / "parametro-golfo" / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json",
    )
    ap.add_argument("--budget-frac", type=float, default=1.0, help="Fracción del presupuesto 3e17 (p. ej. 0.10 para sondas IsoFLOP)")
    ap.add_argument("--pasos", type=int, default=None, help="Override explícito de pasos")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--microbatch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--lang-alpha", type=float, default=0.0)
    ap.add_argument("--byte-lang-beta", type=float, default=0.0)
    ap.add_argument("--wiki-boost", type=float, default=1.0)
    ap.add_argument("--lang-ramp-frac", type=float, default=0.55)
    ap.add_argument("--global-rw-norm", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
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
    canon_map = build_canon_map(tok_path)

    cfg, opt_kw = preset_config_v8(args.preset)
    batch = int(args.batch if args.batch is not None else opt_kw.pop("batch"))
    opt_kw.pop("batch", None)
    ema_alpha = float(opt_kw.pop("ema_alpha", 0.0025))
    router_gamma = float(opt_kw.pop("router_gamma", 0.005))
    opt_kw.pop("target_tokens", None)

    microbatch = int(args.microbatch if args.microbatch is not None else batch)
    assert batch % microbatch == 0, "batch debe ser múltiplo de microbatch"
    if args.muon_lr is not None:
        opt_kw["muon_lr"] = args.muon_lr

    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    model = Sub1V8ForCausalLM(cfg).to(device)
    model.set_canon_map(canon_map)
    opt = NorMuonV4Optimizer(model, batch=batch, **opt_kw)

    muon_step_flops = opt.muon_step_flops()
    # Presupuesto estricto con 1% de margen de seguridad (<= 2.975e17 < 3.000e17)
    strict_cap = int(2.975e17)
    max_steps, _ = max_steps_within_budget_v8(
        model=model,
        batch=batch,
        ctx=CTX,
        muon_step_flops=muon_step_flops,
        budget=strict_cap,
        max_tokens=2_000_000_000,
    )
    if args.pasos is not None:
        total_steps = int(args.pasos)
    else:
        total_steps = max(1, int(round(max_steps * float(args.budget_frac))))
    assert total_steps <= max_steps, f"Pasos ({total_steps}) exceden límite estricto ({max_steps})"

    total_rows = total_steps * batch
    run_report = audit_flops_v8(
        model,
        tokens=total_rows * CTX,
        steps=total_steps,
        muon_step_flops=muon_step_flops,
        ctx=CTX,
    )
    assert run_report["within_3e17_strict"], f"Presupuesto estricto superado: {run_report['flops_total_strict']:.3e}"

    is_probe = (args.pasos is not None) or (args.budget_frac < 0.99)
    print(
        f"[Sub1-V8 {args.preset}] L={cfg.num_hidden_layers} d={cfg.hidden_size} "
        f"GQA={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
        f"MoE={cfg.num_experts}x{cfg.experts_per_token}(e={cfg.moe_expert_dim},s={cfg.moe_shared_dim}) "
        f"Engram={cfg.engram_layers}+post(edim={cfg.engram_dim}) PLE={cfg.ple_dim} "
        f"reweight=({args.lang_alpha},{args.byte_lang_beta},{args.wiki_boost}) | "
        f"tot={run_report['parametros_totales']:,} act={run_report['parametros_activos']:,} | "
        f"steps={total_steps} B={batch} ({run_report['tokens']/1e6:.1f}M tok) | "
        f"6ND={run_report['flops_6nd']:.3e} PR27={run_report['flops_model_causal_pr27']:.3e} "
        f"STRICT+MUON={run_report['flops_total_strict']:.3e} <= 3.000e17",
        flush=True,
    )

    if args.synthetic_smoke:
        rng = np.random.default_rng(args.seed)
        syn_rows = rng.integers(2, VOCAB, size=(total_rows, CTX + 1), dtype=np.int64)
        syn_rows[:, 0] = 1
        data_src = None
        row_weights = None
    else:
        data_src = MultiShardPrefix(args.cache_dir, max_rows=total_rows)
        syn_rows = None
        row_weights = build_row_weights(
            data_src.lang_ids,
            data_src.is_wiki,
            lang_alpha=args.lang_alpha,
            byte_lang_beta=args.byte_lang_beta,
            wiki_boost=args.wiki_boost,
        )

    ema = None if args.no_ema else WeightEMA(model, min_alpha=ema_alpha)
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
    compiled_objective = (
        torch.compile(model.objective) if (use_cuda and not args.no_compile) else model.objective
    )

    cuts = (
        {total_steps: 100}
        if is_probe
        else {max(1, round(total_steps * f)): round(f * 100) for f in CHECKPOINTS}
    )
    bias_freeze_step = int(round(total_steps * 0.90))
    log_every = 100 if total_steps >= 5000 else 50
    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    win_steps = 0

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with open(out / "log.jsonl", "a", encoding="utf-8") as log_f:
        for step in range(start_step, total_steps):
            s_idx = step * batch
            e_idx = s_idx + batch
            batch_np = (
                syn_rows[s_idx:e_idx]
                if syn_rows is not None
                else data_src.slice_tokens(s_idx, e_idx)  # type: ignore[union-attr]
            )
            batch_t = torch.from_numpy(batch_np)

            if row_weights is not None:
                rw_np = row_weights[s_idx:e_idx].copy()
                if args.lang_ramp_frac > 0.0:
                    ramp_p = min(1.0, (step + 1) / max(1.0, total_steps * args.lang_ramp_frac))
                    rw_np = ((1.0 - ramp_p) + ramp_p * rw_np).astype(np.float32)
                rw_t = torch.from_numpy(rw_np)
            else:
                rw_t = None

            opt.zero_grad(set_to_none=True)
            n_chunks = batch // microbatch
            for c_i in range(n_chunks):
                lo = c_i * microbatch
                hi = lo + microbatch
                chunk = batch_t[lo:hi].to(device, non_blocking=use_cuda)
                rw_c = rw_t[lo:hi].to(device, non_blocking=use_cuda) if rw_t is not None else None
                amp_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_cuda
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    loss = compiled_objective(
                        chunk[:, :-1],
                        chunk[:, 1:],
                        row_weights=rw_c,
                        global_rw_norm=args.global_rw_norm,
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
                    "tokens_por_s": round(tps),
                }
                print(json.dumps(rec), file=log_f, flush=True)
                print(rec, flush=True)
                window.zero_()
                win_steps = 0
                mark = time.time()

            if done in cuts:
                export_sd = ema.export_state_dict(model) if ema is not None else None
                save_v8_hf(model, out / f"ck_{cuts[done]:03d}", tok_path, state_dict_override=export_sd)
                if cuts[done] == 100 and args.save_raw_ck100 and ema is not None:
                    save_v8_hf(model, out / "ck_100_raw", tok_path, state_dict_override=None)
                if not is_probe and cuts[done] in (25, 50, 75):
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
                        resume_path,
                    )
                print(f"checkpoint {cuts[done]:03d} ({done * batch * CTX:,} tok)", flush=True)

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
        "lang_alpha": args.lang_alpha,
        "byte_lang_beta": args.byte_lang_beta,
        "wiki_boost": args.wiki_boost,
        "lang_ramp_frac": args.lang_ramp_frac,
        "global_rw_norm": args.global_rw_norm,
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
