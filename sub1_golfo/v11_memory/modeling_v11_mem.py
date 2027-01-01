"""Modelo HF autocontenido Sub1-V11 + Memoria Causal Unificada de Corpus (Suffix-Trie inverso 3..20g + compuerta bayesiana).

100 % PyTorch puro (0 dependencias externas en inferencia/evaluación, compatible con CPU y GPU en FP32/BF16).
Características:
  - Índice exacto sin colisiones de sufijos invertidos de profundidad 2..20 (`sa_corpus` int16 + `sa_idx` int32 + `sa_bucket1` int32)
    construido exclusivamente con las filas de entrenamiento vistas hasta el corte (`<= 500.000` filas distintas, `<eos>=1` estricto).
  - Caché exacta `hot_n3..hot_n7` (indexada directamente por `lo`) para contextos frecuentes con `B_c > 48`.
  - Consulta exacta O(log N) por acotación incremental en 6 bandas (`3g, 4g, 5g, 6g, 7g, largo 8..20g`) con descuento tipo
    Kneser-Ney / suavizado Dirichlet aprendido y retorno exacto de masa residual hacia la red neuronal `p_net`.
  - Compuerta causal con estado bayesiano en línea (EMA causal `<eos>`-aislada del log-likelihood ratio del prefijo + racha
    verbatim de puntero de corpus + entropía y acuerdo con `p_net`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import CausalLMOutput

from .configuration_v11_mem import Sub1V11MemConfig
try:
    from .modeling_v11 import Sub1V11ForCausalLM, doc_ids_from_eos
except ImportError:
    from sub1_golfo.v11_hybrid.modeling_v11 import Sub1V11ForCausalLM, doc_ids_from_eos


def _causal_doc_ema(vals: torch.Tensor, doc_id: torch.Tensor, gamma: float) -> torch.Tensor:
    """EMA causal estricta reiniciada en cada frontera `<eos>` mediante matriz triangular [B, T, T]."""
    b, t = vals.shape
    pos = torch.arange(t, device=vals.device, dtype=torch.float32)
    diff = pos[:, None] - pos[None, :]
    tri = diff >= 0
    w = torch.where(tri, torch.pow(gamma, diff.clamp_min(0.0)), vals.new_zeros(()))
    same_doc = (doc_id[:, :, None] == doc_id[:, None, :]) & tri.unsqueeze(0)
    w_doc = w.unsqueeze(0) * same_doc.float()
    # Normalización por suma de pesos acumulados (EMA sin sesgo de arranque)
    denom = w_doc.sum(dim=-1).clamp_min(1e-6)
    return torch.bmm(w_doc, vals.float().unsqueeze(-1)).squeeze(-1) / denom


def _causal_doc_streak(flag: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
    """Cuenta exactamente cuántos pasos consecutivos `flag == True` terminan en `t` dentro del mismo documento."""
    b, t = flag.shape
    same_prev = torch.zeros((b, t), device=flag.device, dtype=torch.bool)
    if t > 1:
        same_prev[:, 1:] = doc_id[:, 1:] == doc_id[:, :-1]
    cont = flag & same_prev
    # Vectorizado en O(log T) sin bucle por T: índice del último paso donde `not flag` o cambio de doc
    pos = torch.arange(t, device=flag.device, dtype=torch.long).unsqueeze(0).expand(b, t)
    reset = ~flag
    doc_start = ~same_prev
    # Último índice `reset` <= t (si flag[t] es False, streak = 0)
    last_reset = torch.where(reset, pos, torch.full_like(pos, -1)).cummax(dim=-1).values
    last_dstart = torch.where(doc_start, pos, torch.zeros_like(pos)).cummax(dim=-1).values
    start_bound = torch.maximum(last_reset, last_dstart - 1)
    streak = torch.where(flag, pos - start_bound, torch.zeros_like(pos))
    # Si flag[t] es True justo en inicio de doc, start_bound = last_dstart - 1 -> streak = 1; nunca excede frontera
    del cont
    return streak.float()


class CorpusSuffixMemoryModule(nn.Module):
    """Memoria causal unificada de corpus 3..20g con buffers enteros en safetensors y compuerta bayesiana."""

    NUM_BANDS = 6       # [3g, 4g, 5g, 6g, 7g, long 8..20g]
    NUM_FEATS = 60

    def __init__(self, cfg: Sub1V11MemConfig) -> None:
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.eos_id = cfg.eos_token_id
        self.max_depth = cfg.mem_max_depth
        self.hot_thresh = cfg.mem_hot_thresh
        self.hot_topk = cfg.mem_hot_topk

        # Buffers enteros exactos (persisten en safetensors como I16/I32 y nunca se convierten a float)
        self.register_buffer("sa_corpus", torch.zeros(max(1, cfg.mem_corpus_len), dtype=torch.int16))
        self.register_buffer("sa_idx", torch.zeros(max(1, cfg.mem_sa_len), dtype=torch.int32))
        self.register_buffer("sa_bucket1", torch.zeros(cfg.vocab_size + 1, dtype=torch.int32))

        for n in (3, 4, 5, 6, 7):
            n_ent, n_it = cfg.mem_hot_shapes.get(str(n), [0, 0])
            self.register_buffer(f"hot_n{n}_lo", torch.zeros(max(0, n_ent), dtype=torch.int32))
            self.register_buffer(f"hot_n{n}_b", torch.zeros(max(0, n_ent), dtype=torch.int32))
            self.register_buffer(f"hot_n{n}_u", torch.zeros(max(0, n_ent), dtype=torch.int32))
            self.register_buffer(f"hot_n{n}_off", torch.zeros(max(1, n_ent + 1), dtype=torch.int32))
            self.register_buffer(f"hot_n{n}_tok", torch.zeros(max(0, n_it), dtype=torch.int16))
            self.register_buffer(f"hot_n{n}_cnt", torch.zeros(max(0, n_it), dtype=torch.int32))

        # Parámetros entrenables ligeros de suavizado y compuerta (~8.6k params)
        self.alpha_raw = nn.Parameter(torch.tensor([1.0, 0.7, 0.4, 0.2, 0.1, -0.5], dtype=torch.float32))
        self.discount_logit = nn.Parameter(torch.tensor([-0.5, -0.8, -1.2, -1.6, -2.0, -2.8], dtype=torch.float32))

        h = cfg.mem_gate_hidden
        self.gate_norm = nn.LayerNorm(self.NUM_FEATS)
        self.gate_net = nn.Sequential(
            nn.Linear(self.NUM_FEATS, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, 1 + self.NUM_BANDS),
        )
        # Inicialización segura: ~96% red neuronal al comienzo
        nn.init.zeros_(self.gate_net[-1].weight)
        with torch.no_grad():
            self.gate_net[-1].bias.copy_(
                torch.tensor([3.2, -1.5, -1.2, -0.8, -0.5, -0.3, -0.1], dtype=torch.float32)
            )

    def _narrow_interval(
        self,
        lo_a: torch.Tensor,
        hi_a: torch.Tensor,
        tok_a: torch.Tensor,
        d: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Acotación binaria exacta [lower_bound, upper_bound) sobre `sa_corpus[sa_idx[mid] - d]`."""
        m_len = self.sa_idx.size(0)
        max_w = int((hi_a - lo_a).max().item())
        if max_w <= 0:
            return lo_a, lo_a
        n_iter = max(1, max_w.bit_length())

        # Lower bound: primer índice donde val >= tok_a
        l1 = lo_a.clone()
        r1 = hi_a.clone()
        for _ in range(n_iter):
            cond = l1 < r1
            mid = (l1 + r1) >> 1
            safe_mid = mid.clamp_max(m_len - 1)
            val = self.sa_corpus[(self.sa_idx[safe_mid] - d).long()]
            go_right = cond & (val < tok_a)
            l1 = torch.where(go_right, mid + 1, l1)
            r1 = torch.where(cond & (~go_right), mid, r1)

        # Upper bound: primer índice donde val > tok_a (arranca desde l1!)
        l2 = l1.clone()
        r2 = hi_a.clone()
        rem_w = int((r2 - l2).max().item())
        if rem_w > 0:
            n_iter2 = max(1, rem_w.bit_length())
            for _ in range(n_iter2):
                cond = l2 < r2
                mid = (l2 + r2) >> 1
                safe_mid = mid.clamp_max(m_len - 1)
                val = self.sa_corpus[(self.sa_idx[safe_mid] - d).long()]
                go_right = cond & (val <= tok_a)
                l2 = torch.where(go_right, mid + 1, l2)
                r2 = torch.where(cond & (~go_right), mid, r2)

        return l1, l2

    @torch.no_grad()
    def extract_raw_bands(
        self,
        ids: torch.Tensor,
        doc_id: torch.Tensor,
    ) -> dict[str, Any]:
        """Ejecuta búsqueda exacta en el Suffix-Trie inverso (órdenes 3..20) y extrae (toks, cnts, B, U) sin gradiente.

        Devuelve tensores compactos reutilizables tanto en inferencia (`forward`) como para ajustar la compuerta en milisegundos.
        """
        b, t = ids.shape
        q_tot = b * t
        dev = ids.device
        idx_dev = self.sa_idx.device

        # Si el índice está en CPU y los ids en GPU (o ambos en el mismo dispositivo), operamos en idx_dev
        ids_q = ids.to(idx_dev, dtype=torch.int64)
        doc_q = doc_id.to(idx_dev, dtype=torch.int64)
        t0 = ids_q.reshape(-1)
        valid0 = (t0 != self.eos_id) & (t0 >= 0) & (t0 < self.vocab_size)
        t0_safe = t0.clamp(0, self.vocab_size - 1)

        lo = torch.where(valid0, self.sa_bucket1[t0_safe], torch.zeros(q_tot, device=idx_dev, dtype=torch.int32))
        hi = torch.where(valid0, self.sa_bucket1[t0_safe + 1], torch.zeros(q_tot, device=idx_dev, dtype=torch.int32))
        active = valid0 & (hi > lo)

        band_lo = [torch.zeros(q_tot, device=idx_dev, dtype=torch.int32) for _ in range(self.NUM_BANDS)]
        band_hi = [torch.zeros(q_tot, device=idx_dev, dtype=torch.int32) for _ in range(self.NUM_BANDS)]
        best_long_len = torch.zeros(q_tot, device=idx_dev, dtype=torch.int32)
        deepest_lo = torch.zeros(q_tot, device=idx_dev, dtype=torch.int32)
        deepest_hi = torch.zeros(q_tot, device=idx_dev, dtype=torch.int32)
        deepest_len = torch.zeros(q_tot, device=idx_dev, dtype=torch.int32)

        max_d = min(self.max_depth - 1, t - 1)
        for d in range(1, max_d + 1):
            # Token x_{t - d} estrictamente dentro del mismo documento y distinto de <eos>
            shifted = F.pad(ids_q[:, :-d], (d, 0), value=self.eos_id)
            same_d = F.pad(doc_q[:, d:] == doc_q[:, :-d], (d, 0), value=False)
            tok_d = shifted.reshape(-1)
            ok_d = same_d.reshape(-1) & (tok_d != self.eos_id)
            active = active & ok_d
            if not active.any():
                break

            idx_act = active.nonzero(as_tuple=False).squeeze(-1)
            nl, nh = self._narrow_interval(lo[idx_act], hi[idx_act], tok_d[idx_act].to(torch.int16), d)
            lo[idx_act] = nl
            hi[idx_act] = nh
            still = nh > nl
            active[idx_act] = still
            if not still.any():
                break

            hit_idx = idx_act[still]
            hit_l = nl[still]
            hit_h = nh[still]
            ctx_len = d + 1  # d=1 -> 2 tokens contexto (3-grama); d=5 -> 6 tokens (7-grama); d=6..19 -> 8..20-grama

            if 1 <= d <= 5:
                band_lo[d - 1][hit_idx] = hit_l
                band_hi[d - 1][hit_idx] = hit_h
            elif d >= 6:
                band_lo[5][hit_idx] = hit_l
                band_hi[5][hit_idx] = hit_h
                best_long_len[hit_idx] = ctx_len

            if d >= 3:  # contexto >= 4 tokens para racha verbatim de puntero
                deepest_lo[hit_idx] = hit_l
                deepest_hi[hit_idx] = hit_h
                deepest_len[hit_idx] = ctx_len

        # Calcular racha verbatim causal: ¿alguna de las <= 8 posiciones del match profundo en t es pos(t-1) + 1?
        k_pos = 8
        dp_cnt = (deepest_hi - deepest_lo).clamp_min(0)
        dp_has = (dp_cnt > 0) & (dp_cnt <= 32)
        dp_pos = torch.full((q_tot, k_pos), -10, device=idx_dev, dtype=torch.int32)
        if dp_has.any():
            hi_idx = dp_has.nonzero(as_tuple=False).squeeze(-1)
            ar_p = torch.arange(k_pos, device=idx_dev, dtype=torch.int32)[None, :]
            c_sub = dp_cnt[hi_idx]
            l_sub = deepest_lo[hi_idx]
            v_p = ar_p < c_sub[:, None]
            gather_idx = (l_sub[:, None] + ar_p.clamp_max(self.hot_thresh)).clamp_max(self.sa_idx.size(0) - 1)
            dp_pos[hi_idx] = torch.where(v_p, self.sa_idx[gather_idx.long()], torch.full_like(gather_idx, -10))

        dp_pos_bt = dp_pos.view(b, t, k_pos)
        is_verb = torch.zeros((b, t), device=idx_dev, dtype=torch.bool)
        if t > 1:
            prev_p = dp_pos_bt[:, :-1, :]  # [B, T-1, K]
            curr_p = dp_pos_bt[:, 1:, :]   # [B, T-1, K]
            same_prev = doc_q[:, 1:] == doc_q[:, :-1]
            # Comprueba curr_p == prev_p + 1 con ambos válidos (>= 0)
            match_p = (
                (curr_p.unsqueeze(-1) == (prev_p.unsqueeze(-2) + 1))
                & (curr_p.unsqueeze(-1) >= 0)
                & (prev_p.unsqueeze(-2) >= 0)
            ).any(dim=(-1, -2))
            is_verb[:, 1:] = match_p & same_prev
        verb_streak = _causal_doc_streak(is_verb, doc_q)

        # Extraer (toks, cnts, B, U) exactos por cada una de las 6 bandas con ancho fijo `K_out = max(hot_topk, hot_thresh)`
        # Nota: como cada posición fría tiene <= 48 entradas y caliente <= 24 entradas, k_slots = hot_thresh (48) unifica ambos!
        k_slots = max(self.hot_thresh, self.hot_topk)
        band_toks = torch.zeros((self.NUM_BANDS, q_tot, k_slots), device=idx_dev, dtype=torch.int16)
        band_cnts = torch.zeros((self.NUM_BANDS, q_tot, k_slots), device=idx_dev, dtype=torch.int32)
        band_B = torch.zeros((self.NUM_BANDS, q_tot), device=idx_dev, dtype=torch.int32)
        band_U = torch.zeros((self.NUM_BANDS, q_tot), device=idx_dev, dtype=torch.int32)

        k_cold = self.hot_thresh
        ar_cold = torch.arange(k_cold, device=idx_dev, dtype=torch.int32)[None, :]
        ar_hot = torch.arange(self.hot_topk, device=idx_dev, dtype=torch.int32)[None, :]
        m_len = self.sa_idx.size(0)
        c_len = self.sa_corpus.size(0)

        for o in range(self.NUM_BANDS):
            lo_o = band_lo[o]
            hi_o = band_hi[o]
            cnt_o = (hi_o - lo_o).clamp_min(0)
            has_o = cnt_o > 0
            if not has_o.any():
                continue

            if o < 5:
                hot_mask = cnt_o > self.hot_thresh
                cold_mask = has_o & (~hot_mask)
            else:
                # Banda 5 (8..20g): casi siempre <= hot_thresh; si > hot_thresh en boilerplate extremo, muestreamos los primeros k_cold
                hot_mask = torch.zeros_like(has_o)
                cold_mask = has_o

            # 1) Consultas frías (1 <= B <= hot_thresh): 100 % exactas desde sa_idx + sa_corpus
            if cold_mask.any():
                c_idx = cold_mask.nonzero(as_tuple=False).squeeze(-1)
                c_lo = lo_o[c_idx]
                c_b_raw = cnt_o[c_idx]
                c_b_eff = c_b_raw.clamp_max(k_cold)
                vm = ar_cold < c_b_eff[:, None]
                s_idx = (c_lo[:, None] + ar_cold).clamp_max(m_len - 1)
                pos_next = (self.sa_idx[s_idx.long()] + 1).clamp_max(c_len - 1)
                raw_t = torch.where(vm, self.sa_corpus[pos_next.long()], torch.full_like(pos_next, -1, dtype=torch.int16))

                # Deduplicación exacta vectorizada O(K^2) en [N_cold, k_cold, k_cold] (en trozos de 4096)
                n_cold = c_idx.size(0)
                chunk_sz = 4096
                tri_l = torch.ones((k_cold, k_cold), device=idx_dev, dtype=torch.bool).tril(diagonal=-1)
                for s0 in range(0, n_cold, chunk_sz):
                    s1 = min(n_cold, s0 + chunk_sz)
                    sl = c_idx[s0:s1]
                    rt = raw_t[s0:s1]
                    v_sl = vm[s0:s1]
                    eq = (rt.unsqueeze(-1) == rt.unsqueeze(-2)) & v_sl.unsqueeze(-1) & v_sl.unsqueeze(-2)
                    cnt_slot = eq.sum(dim=-1, dtype=torch.int32)
                    is_first = (~(eq & tri_l.unsqueeze(0)).any(dim=-1)) & v_sl
                    u_cnt = is_first.sum(dim=-1, dtype=torch.int32)
                    a_uniq = torch.where(is_first, cnt_slot, torch.zeros_like(cnt_slot))
                    t_uniq = torch.where(is_first, rt, torch.zeros_like(rt))
                    band_toks[o, sl, :k_cold] = t_uniq
                    band_cnts[o, sl, :k_cold] = a_uniq
                    band_B[o, sl] = c_b_eff[s0:s1]
                    band_U[o, sl] = u_cnt

            # 2) Consultas calientes (B > 48, órdenes 3..7): búsqueda exacta por `lo` en hot_n{n}_lo
            if hot_mask.any():
                order_n = o + 3
                h_lo_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_lo")
                if h_lo_tbl.numel() > 0:
                    h_b_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_b")
                    h_u_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_u")
                    h_off_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_off")
                    h_tok_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_tok")
                    h_cnt_tbl: torch.Tensor = getattr(self, f"hot_n{order_n}_cnt")

                    h_idx = hot_mask.nonzero(as_tuple=False).squeeze(-1)
                    q_lo = lo_o[h_idx]
                    pos_h = torch.searchsorted(h_lo_tbl, q_lo).clamp_max(h_lo_tbl.size(0) - 1)
                    matched = h_lo_tbl[pos_h] == q_lo
                    if matched.any():
                        h_idx = h_idx[matched]
                        pos_h = pos_h[matched]
                        off0 = h_off_tbl[pos_h]
                        off1 = h_off_tbl[pos_h + 1]
                        n_st = (off1 - off0).clamp(0, self.hot_topk)
                        vh = ar_hot < n_st[:, None]
                        g_idx = (off0[:, None] + ar_hot).clamp_max(max(0, h_tok_tbl.size(0) - 1))
                        toks_h = torch.where(vh, h_tok_tbl[g_idx.long()], torch.zeros_like(g_idx, dtype=torch.int16))
                        cnts_h = torch.where(vh, h_cnt_tbl[g_idx.long()], torch.zeros_like(g_idx, dtype=torch.int32))
                        band_toks[o, h_idx, : self.hot_topk] = toks_h
                        band_cnts[o, h_idx, : self.hot_topk] = cnts_h
                        band_B[o, h_idx] = h_b_tbl[pos_h]
                        band_U[o, h_idx] = h_u_tbl[pos_h]

        return {
            "band_toks": band_toks.view(self.NUM_BANDS, b, t, k_slots).to(dev),
            "band_cnts": band_cnts.view(self.NUM_BANDS, b, t, k_slots).to(dev),
            "band_B": band_B.view(self.NUM_BANDS, b, t).to(dev),
            "band_U": band_U.view(self.NUM_BANDS, b, t).to(dev),
            "best_long_len": best_long_len.view(b, t).to(dev),
            "verb_streak": verb_streak.to(dev),
        }

    def mix_with_network(
        self,
        ids: torch.Tensor,
        doc_id: torch.Tensor,
        p_net: torch.Tensor,
        raw: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Mezcla diferenciable `p_net` + 6 bandas de memoria mediante suavizado aprendido y compuerta bayesiana causal."""
        b, t, v = p_net.shape
        dev = p_net.device

        band_toks = raw["band_toks"].long()           # [6, B, T, K]
        band_cnts = raw["band_cnts"].float()          # [6, B, T, K]
        band_B = raw["band_B"].float()                # [6, B, T]
        band_U = raw["band_U"].float()                # [6, B, T]
        best_long_len = raw["best_long_len"].float()  # [B, T]
        verb_streak = raw["verb_streak"].float()      # [B, T]

        alphas = F.softplus(self.alpha_raw.float()).view(self.NUM_BANDS, 1, 1, 1)
        discounts = (0.85 * torch.sigmoid(self.discount_logit.float())).view(self.NUM_BANDS, 1, 1, 1)

        has_b = band_B > 0.0                                                       # [6, B, T]
        # Distribución suavizada p_tilde_o(v) = max(A_o(v) - d_o, 0) / (B_o + alpha_o)
        pos_cnt = band_cnts > 0.0
        num = torch.where(pos_cnt, (band_cnts - discounts).clamp_min(0.0), torch.zeros_like(band_cnts))
        denom = (band_B.unsqueeze(-1) + alphas).clamp_min(1e-6)
        p_tilde = torch.where(has_b.unsqueeze(-1), num / denom, torch.zeros_like(num))  # [6, B, T, K]
        M_o = p_tilde.sum(dim=-1).clamp(0.0, 1.0)                                       # [6, B, T]

        # Estadísticas de la red neuronal en t (estrictamente causales)
        p_net_f = p_net.float()
        net_ent = -(p_net_f * p_net_f.clamp_min(1e-30).log()).sum(dim=-1) / math.log(float(v))
        net_top1 = p_net_f.max(dim=-1).values

        # Acuerdo cruzado sum_v p_tilde_o(v) * p_net(v) en cada banda
        # p_net_at_toks: [6, B, T, K]
        p_net_exp = p_net_f.unsqueeze(0).expand(self.NUM_BANDS, b, t, v)
        p_net_gather = torch.gather(p_net_exp, dim=-1, index=band_toks)
        agree_o = (p_tilde * p_net_gather).sum(dim=-1)                                  # [6, B, T]
        top1_o = p_tilde.max(dim=-1).values                                             # [6, B, T]
        div_o = torch.where(has_b, band_U / band_B.clamp_min(1.0), torch.zeros_like(band_U))

        # Posición dentro del documento actual (reset en cada <eos>)
        pos_t = torch.arange(t, device=dev, dtype=torch.long).unsqueeze(0).expand(b, t)
        doc_start_mask = torch.zeros((b, t), device=dev, dtype=torch.bool)
        doc_start_mask[:, 0] = True
        if t > 1:
            doc_start_mask[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
        last_ds = torch.where(doc_start_mask, pos_t, torch.zeros_like(pos_t)).cummax(dim=-1).values
        pos_in_doc = torch.log1p((pos_t - last_ds).float()) / 7.0

        # Evidencia bayesiana causal del prefijo (usa predicciones de t-1 evaluadas sobre el token YA observado x_t!)
        prev_llr_short = torch.zeros((b, t), device=dev, dtype=torch.float32)
        prev_llr_long = torch.zeros((b, t), device=dev, dtype=torch.float32)
        prev_hit_long = torch.zeros((b, t), device=dev, dtype=torch.float32)
        prev_was_long = torch.zeros((b, t), device=dev, dtype=torch.float32)

        if t > 1:
            same_prev = doc_id[:, 1:] == doc_id[:, :-1]
            obs_x = ids[:, 1:]  # [B, T-1]: token observado en t (cuando ya estamos en posición t prediciendo t+1!)
            # Probabilidad que dio p_net[t-1] al token obs_x
            p_net_prev = torch.gather(p_net_f[:, :-1, :], dim=-1, index=obs_x.unsqueeze(-1)).squeeze(-1)

            # Probabilidad que dieron las bandas cortas (media ponderada de 3..7g activas) y largas (6..20g) en t-1 a obs_x
            tok_prev = band_toks[:, :, :-1, :]       # [6, B, T-1, K]
            pt_prev = p_tilde[:, :, :-1, :]          # [6, B, T-1, K]
            M_prev = M_o[:, :, :-1]                  # [6, B, T-1]
            has_prev = has_b[:, :, :-1]              # [6, B, T-1]
            eq_obs = (tok_prev == obs_x[None, :, :, None]) & (pt_prev > 0.0)
            p_mem_obs = (pt_prev * eq_obs.float()).sum(dim=-1)  # [6, B, T-1]
            # Mezcla local de diagnóstico: p_mem_obs + (1 - M_prev) * p_net_prev
            p_diag = p_mem_obs + (1.0 - M_prev) * p_net_prev.unsqueeze(0)

            # Short = mejor orden disponible entre 3..6g (bandas 0..3)
            has_short = has_prev[:4].any(dim=0) & same_prev
            # Tomamos la banda más alta activa entre 0..3
            ord_idx_s = (has_prev[:4].float() * torch.arange(1, 5, device=dev).view(4, 1, 1)).argmax(dim=0)
            p_s_prev = torch.gather(p_diag[:4], dim=0, index=ord_idx_s.unsqueeze(0)).squeeze(0)
            llr_s = (p_s_prev.clamp_min(1e-6).log() - p_net_prev.clamp_min(1e-6).log()).clamp(-6.0, 6.0)
            prev_llr_short[:, 1:] = torch.where(has_short, llr_s, torch.zeros_like(llr_s))

            # Long = mejor orden disponible entre 7g y 8..20g (bandas 4..5)
            has_long = has_prev[4:6].any(dim=0) & same_prev
            use_b5 = has_prev[5]
            p_l_prev = torch.where(use_b5, p_diag[5], p_diag[4])
            llr_l = (p_l_prev.clamp_min(1e-6).log() - p_net_prev.clamp_min(1e-6).log()).clamp(-6.0, 6.0)
            prev_llr_long[:, 1:] = torch.where(has_long, llr_l, torch.zeros_like(llr_l))
            prev_was_long[:, 1:] = has_long.float()

            # ¿Coincidió obs_x con el top-1 exacto de la banda larga en t-1?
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

        # Ensamblar vector de 60 características estrictamente causales [B, T, 60]
        feat_list = [
            net_ent,
            net_top1,
            pos_in_doc,
            has_b.any(dim=0).float(),
        ]
        for o in range(self.NUM_BANDS):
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
        feats = torch.stack(feat_list, dim=-1)  # [B, T, 60]

        g_logits = self.gate_net(self.gate_norm(feats.to(self.gate_norm.weight.dtype))).float()
        # Enmascarar bandas sin aciertos para que nunca roben peso inútilmente
        band_absent = torch.cat([torch.zeros((b, t, 1), device=dev, dtype=torch.bool), ~has_b.permute(1, 2, 0)], dim=-1)
        g_logits = g_logits.masked_fill(band_absent, -1e9)
        w = F.softmax(g_logits, dim=-1)  # [B, T, 7]

        w_net = w[..., 0]
        w_mem = w[..., 1:].permute(2, 0, 1)  # [6, B, T]
        # Toda masa residual (1 - M_o) de cada banda retorna exactamente a p_net!
        net_scale = w_net + (w_mem * (1.0 - M_o)).sum(dim=0)  # [B, T]
        probs = p_net_f * net_scale.unsqueeze(-1)

        # Dispersar masa de las 6 bandas al vocabulario [B, T, V]
        # [6, B, T, K] -> [B, T, 6*K]
        add_w = (w_mem.unsqueeze(-1) * p_tilde).permute(1, 2, 0, 3).reshape(b, t, -1)
        add_idx = band_toks.permute(1, 2, 0, 3).reshape(b, t, -1)
        probs = probs.scatter_add(-1, add_idx, add_w)
        return probs.clamp_min(1e-30).log()


class Sub1V11MemForCausalLM(Sub1V11ForCausalLM):
    """Sub1-V11 + memoria causal unificada de corpus (3..20g exactos + compuerta bayesiana)."""

    config_class = Sub1V11MemConfig

    def __init__(self, config: Sub1V11MemConfig) -> None:
        super().__init__(config)
        self.mem_cfg = config
        self.corpus_memory = CorpusSuffixMemoryModule(config) if config.mem_enabled else None

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutput:
        base_out = super().forward(input_ids=input_ids, attention_mask=attention_mask, labels=None, **kwargs)
        logp_net = base_out.logits
        if self.corpus_memory is not None and self.mem_cfg.mem_enabled and self.corpus_memory.sa_idx.numel() > 1:
            doc_id = doc_ids_from_eos(input_ids, self.cfg.eos_token_id)
            p_net = logp_net.float().exp()
            raw = self.corpus_memory.extract_raw_bands(input_ids, doc_id)
            logp = self.corpus_memory.mix_with_network(input_ids, doc_id, p_net, raw).to(logp_net.dtype)
        else:
            logp = logp_net

        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=logp)


Sub1V11MemForCausalLM.register_for_auto_class("AutoModelForCausalLM")
