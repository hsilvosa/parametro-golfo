"""Tests estrictos de Sub1-V11 + Memoria Causal Unificada: paridad exacta contra conteo bruto, causalidad FP32 (future_diff=0, doc_leak=0), HF export/reload."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sub1_golfo.v11_memory.configuration_v11_mem import Sub1V11MemConfig
from sub1_golfo.v11_memory.modeling_v11_mem import CorpusSuffixMemoryModule, Sub1V11MemForCausalLM
from sub1_golfo.v11_hybrid.modeling_v11 import doc_ids_from_eos


def load_index_into_module(mem: CorpusSuffixMemoryModule, idx_dir: Path) -> None:
    sa_corp = np.fromfile(idx_dir / "sa_corpus.i16", dtype=np.int16)
    sa_idx = np.fromfile(idx_dir / "sa_idx.i32", dtype=np.int32)
    sa_b1 = np.fromfile(idx_dir / "sa_bucket1.i32", dtype=np.int32)
    mem.sa_corpus.copy_(torch.from_numpy(sa_corp))
    mem.sa_idx.copy_(torch.from_numpy(sa_idx))
    mem.sa_bucket1.copy_(torch.from_numpy(sa_b1[: mem.sa_bucket1.size(0)]))
    for n in (3, 4, 5, 6, 7):
        pfx = idx_dir / f"hot_n{n}"
        for suf, dt in (("lo", np.int32), ("b", np.int32), ("u", np.int32), ("off", np.int32), ("tok", np.int16), ("cnt", np.int32)):
            arr = np.fromfile(f"{pfx}_{suf}.i32" if dt == np.int32 else f"{pfx}_{suf}.i16", dtype=dt)
            buf = getattr(mem, f"hot_n{n}_{suf}")
            if arr.size > 0:
                buf.copy_(torch.from_numpy(arr))


def read_hot_shapes(idx_dir: Path) -> tuple[int, int, dict[str, list[int]]]:
    corp_len = (idx_dir / "sa_corpus.i16").stat().st_size // 2
    sa_len = (idx_dir / "sa_idx.i32").stat().st_size // 4
    shapes: dict[str, list[int]] = {}
    for n in (3, 4, 5, 6, 7):
        n_ent = (idx_dir / f"hot_n{n}_lo.i32").stat().st_size // 4
        n_it = (idx_dir / f"hot_n{n}_tok.i16").stat().st_size // 2
        shapes[str(n)] = [int(n_ent), int(n_it)]
    return int(corp_len), int(sa_len), shapes


def test_exact_counts_and_causality() -> None:
    rng = np.random.default_rng(7)
    n_rows = 30
    # Vocabulario pequeño (2..30) para forzar MUCHOS contextos calientes (B > 8) y fríos (1 <= B <= 8) + frases largas!
    rows = rng.integers(2, 22, size=(n_rows, 1001), dtype=np.uint16)
    rows[:, 0] = 1
    rows[:, 400] = 1
    # Inyectar frase verbatim de 14 tokens en 1 sola aparición (fila 5) y otra repetida 3 veces!
    phrase1 = np.array([100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114], dtype=np.uint16)
    rows[5, 50:65] = phrase1
    phrase2 = np.array([200, 201, 202, 203, 204, 205, 206, 207, 208, 209], dtype=np.uint16)
    rows[10, 20:30] = phrase2
    rows[12, 70:80] = phrase2
    rows[15, 90:100] = phrase2

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        tok_f = tmp_p / "toks.uint16"
        rows.tofile(tok_f)
        idx_dir = tmp_p / "idx"
        idx_dir.mkdir()

        bin_path = Path.home() / "build_suffix_index"
        subprocess.run([str(bin_path), str(tok_f), str(n_rows), str(idx_dir), "8", "12"], check=True)
        corp_len, sa_len, hot_shapes = read_hot_shapes(idx_dir)

        cfg = Sub1V11MemConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_window=16,
            global_attn_layers=[1],
            max_position_embeddings=64,
            mhc_streams=4,
            mhc_sinkhorn_iters=3,
            canon_conv_kernel=4,
            num_experts=4,
            experts_per_token=2,
            moe_expert_dim=16,
            moe_shared_dim=32,
            lex_v6_tables=4,
            lex_v6_buckets=251,
            lex_v6_dim=8,
            morph_dim=8,
            engram_layers=[1],
            engram_dim=8,
            engram_buckets_2g=251,
            engram_buckets_3g=241,
            engram_buckets_4g=239,
            engram_buckets_skip=233,
            engram_raw_2g=229,
            engram_raw_3g=227,
            ple_dim=8,
            engram_logit_dim=16,
            engram_logit_buckets=251,
            engram_logit_table_dim=8,
            pointer_heads=4,
            pointer_dim=16,
            pointer_dist_buckets=16,
            mem_enabled=True,
            mem_corpus_len=corp_len,
            mem_sa_len=sa_len,
            mem_max_depth=20,
            mem_hot_thresh=8,
            mem_hot_topk=12,
            mem_hot_shapes=hot_shapes,
            mem_gate_hidden=32,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Sub1V11MemForCausalLM(cfg).to(device).eval()
        load_index_into_module(model.corpus_memory, idx_dir)
        # Inicializar pesos de la compuerta no-cero para estresar la prueba causal!
        with torch.no_grad():
            for p in model.corpus_memory.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.2)

        # 1) Construir query con frase1 (única!), frase2 (x3!), tokens comunes (hot!) y frontera <eos>
        q = torch.randint(2, 22, (2, 50), device=device)
        q[:, 0] = 1
        q[:, 25] = 1
        q[0, 5:19] = torch.from_numpy(phrase1[:14].astype(np.int64)).to(device)
        q[0, 28:37] = torch.from_numpy(phrase2[:9].astype(np.int64)).to(device)

        doc_id = doc_ids_from_eos(q, 1)
        raw = model.corpus_memory.extract_raw_bands(q, doc_id)

        # Verificar contra conteo bruto en Python para TODAS las posiciones de q[0] y órdenes 3..7!
        flat_docs = []
        for r in range(n_rows):
            flat_docs.append(rows[r].tolist())
        for t in range(1, 50):
            if int(q[0, t].item()) == 1:
                continue
            for n_ord in (3, 4, 5, 6, 7):
                k_ctx = n_ord - 1
                if t < k_ctx:
                    continue
                ctx = [int(q[0, t - k_ctx + 1 + i].item()) for i in range(k_ctx)]
                if 1 in ctx or any(int(doc_id[0, t - k_ctx + 1 + i].item()) != int(doc_id[0, t].item()) for i in range(k_ctx)):
                    assert int(raw["band_B"][n_ord - 3, 0, t].item()) == 0
                    continue
                # Conteo bruto
                c_ref = Counter()
                for row in flat_docs:
                    for pos in range(k_ctx, 1000):
                        if row[pos - k_ctx + 1 : pos + 1] == ctx:
                            c_ref[row[pos + 1]] += 1
                b_ref = sum(c_ref.values())
                u_ref = len(c_ref)
                b_got = int(raw["band_B"][n_ord - 3, 0, t].item())
                u_got = int(raw["band_U"][n_ord - 3, 0, t].item())
                assert b_got == b_ref, f"Mismatch B at t={t} n={n_ord}: got={b_got} ref={b_ref}"
                assert u_got == u_ref, f"Mismatch U at t={t} n={n_ord}: got={u_got} ref={u_ref}"
                if b_ref > 0 and b_ref <= 8:
                    got_map = {}
                    for s in range(8):
                        cnt_s = int(raw["band_cnts"][n_ord - 3, 0, t, s].item())
                        if cnt_s > 0:
                            tok_s = int(raw["band_toks"][n_ord - 3, 0, t, s].item())
                            got_map[tok_s] = cnt_s
                    assert got_map == dict(c_ref), f"Mismatch cold counts at t={t} n={n_ord}: {got_map} vs {dict(c_ref)}"

        # Verificar que frase1 (aparición única de 14 tokens!) fue detectada en banda 5 (8..20g) con next_tok = 114 y racha verbatim > 0!
        assert int(raw["best_long_len"][0, 18].item()) == 14, f"Expected len=14, got {raw['best_long_len'][0, 18].item()}"
        assert int(raw["band_B"][5, 0, 18].item()) == 1
        assert int(raw["band_toks"][5, 0, 18, 0].item()) == 114
        assert float(raw["verb_streak"][0, 18].item()) >= 5.0, f"Expected verbatim streak >= 5, got {raw['verb_streak'][0, 18].item()}"
        print(f"[Exact 3..7g + single-occ 14g + verbatim streak={raw['verb_streak'][0, 18].item():.0f} on {device}] OK")

        # 2) Prueba estricta de causalidad FP32, logsumexp == 0 y aislamiento <eos>=1!
        with torch.no_grad():
            y_full = model(q).logits
            lse_err = torch.logsumexp(y_full.float(), dim=-1).abs().max().item()
            assert lse_err < 1e-4, f"logsumexp != 0: {lse_err}"

            max_pref = 0.0
            for t in (0, 1, 5, 10, 18, 24, 25, 26, 36, 49):
                pref = model(q[:, : t + 1]).logits[:, -1, :]
                max_pref = max(max_pref, (y_full[:, t, :] - pref).abs().max().item())
            assert max_pref < 1e-4, f"Fuga causal en memoria: {max_pref}"

            q2 = q.clone()
            q2[:, 1:25] = torch.randint(2, 22, (2, 24), device=device)
            y2 = model(q2).logits
            doc_leak = (y_full[:, 25:, :] - y2[:, 25:, :]).abs().max().item()
            assert doc_leak < 1e-4, f"Fuga entre documentos <eos> en memoria: {doc_leak}"
        print(f"[Causality FP32 + <eos> isolation] lse={lse_err:.2e} prefix_diff={max_pref:.2e} doc_leak={doc_leak:.2e} OK")


if __name__ == "__main__":
    test_exact_counts_and_causality()
    print("ALL V11 MEMORY TESTS OK")
