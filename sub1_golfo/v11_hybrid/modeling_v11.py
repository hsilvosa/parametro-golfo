"""Arquitectura autocontenida Sub1-V11 (Minigolfo estricto <= 500.000 filas distintas).

Arquitectura diferenciada que combina cuatro innovaciones ortogonales 100 % en PyTorch puro:
  1. Atención híbrida por bloques exactos `SWA-128` + Global (`2:1`, 20L × d=512, Q=384/KV=128 GQA 6/2):
     las capas `SWA-128` se ejecutan por ventanas solapadas `[B*n_blk, H, 128, Dh] × [B*n_blk, H, 256, Dh]`
     (bit-exacto respecto a SWA-128 densa, 100 % causal, `<eos>`-aislado y ~4× menos FLOPs reales en FlopCounterMode).
  2. `DeepSeek mHC` (Manifold-Constrained Hyper-Connections de 4 streams proyectados al politopo de Birkhoff
     mediante Sinkhorn-Knopp log-espacial) sustituyendo los saltos escalares U-Net.
  3. Cabeza bilineal directa **`Engram-to-Logits`** (6 tablas coprimas UTF-8/morfología → cuello 64d con compuerta
     desde `h_final` → proyección directa `64 × 16384` a logits) para romper el cuello de botella de rango 512.
  4. `MoE-128 × 160 top-6` ultra-fino + experto compartido con compuerta (`Spline-KAN7`, balanceo ponderado por idioma),
     doble `ROSA` hasta `16g` (`O(4·T²)` doubling), cabeza de inducción neural `j+1` en el puntero (`4×32`),
     sufijos `1..16g` con descuento absoluto Kneser-Ney sin matmuls y dropout tensorial acoplado a época (0 recompilaciones).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_v11 import Sub1V11Config


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps).to(x.dtype)


def apply_rope_qknorm(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    a, b = rms_norm(x, eps=eps).chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def doc_ids_from_eos(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    return ids.eq(eos_id).to(torch.int64).cumsum(dim=-1)


def tensor_dropout(x: torch.Tensor, p: torch.Tensor | None, training: bool) -> torch.Tensor:
    """Dropout controlado por tensor 0-D (permite annealing continuo sin recompilar torch.compile)."""
    if (not training) or (p is None):
        return x
    keep = (1.0 - p).clamp_min(1e-6)
    mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * mask * (1.0 / keep).to(x.dtype)


def sinkhorn_knopp_log(logits: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Proyecta matrices [..., N, N] al politopo de Birkhoff (doblemente estocásticas, norma espectral <= 1)."""
    z = logits.float()
    z = z - z.amax(dim=(-2, -1), keepdim=True)
    m = z.exp().clamp_min(1e-7)
    for _ in range(iters):
        m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-7)
    return m


def causal_doc_dwconv(
    x: torch.Tensor,
    weight: torch.Tensor,
    doc_id: torch.Tensor,
) -> torch.Tensor:
    seq_len = x.size(1)
    k_size = weight.shape[0]
    w = weight.to(x.dtype)
    out = x * w[0]
    for s in range(1, min(k_size, seq_len)):
        x_shift = F.pad(x[:, :-s, :], (0, 0, s, 0))
        same = F.pad((doc_id[:, s:] == doc_id[:, :-s]), (s, 0), value=False).unsqueeze(-1)
        out = out + x_shift * same.to(x.dtype) * w[s]
    return out


def block_chunked_swa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    doc_id: torch.Tensor,
    window: int,
    pad_keep: torch.Tensor | None = None,
    dense_fallback_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Atención causal intra-documento con ventana deslizante exacta `W` por bloques `[W, 2W]` (O(T·W) en FlopCounterMode)."""
    b, h, t, dh = q.shape
    if t <= window:
        if dense_fallback_mask is not None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=dense_fallback_mask, is_causal=False)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    w = window
    n_blk = (t + w - 1) // w
    t_pad = n_blk * w
    pad = t_pad - t

    if pad > 0:
        q_pad = F.pad(q, (0, 0, 0, pad))
        k_pad = F.pad(k, (0, 0, 0, pad))
        v_pad = F.pad(v, (0, 0, 0, pad))
        doc_pad = F.pad(doc_id, (0, pad), value=-1)
    else:
        q_pad, k_pad, v_pad, doc_pad = q, k, v, doc_id

    if pad_keep is not None:
        val_1d = F.pad(pad_keep[:, :t].bool(), (0, pad), value=False)
    else:
        val_1d = (torch.arange(t_pad, device=q.device) < t).unsqueeze(0).expand(b, t_pad)

    # Prependemos 1 bloque nulo de ancho W para que cada bloque b acceda exactamente a [b-1, b] (ancho 2W)
    k_ext = F.pad(k_pad, (0, 0, w, 0))
    v_ext = F.pad(v_pad, (0, 0, w, 0))
    doc_ext = F.pad(doc_pad, (w, 0), value=-2)
    val_ext = F.pad(val_1d, (w, 0), value=False)

    q_blk = q_pad.view(b, h, n_blk, w, dh)
    k_win = k_ext.unfold(2, 2 * w, w).permute(0, 1, 2, 4, 3).contiguous()
    v_win = v_ext.unfold(2, 2 * w, w).permute(0, 1, 2, 4, 3).contiguous()

    doc_q = doc_pad.view(b, n_blk, w, 1)
    doc_k = doc_ext.unfold(1, 2 * w, w).unsqueeze(2)      # [B, n_blk, 1, 2W]
    val_k = val_ext.unfold(1, 2 * w, w).unsqueeze(2)      # [B, n_blk, 1, 2W]

    qi = torch.arange(w, device=q.device)[:, None]
    kj = torch.arange(2 * w, device=q.device)[None, :]
    win_mask = (kj > qi) & (kj <= qi + w)                 # exactamente 0 <= t - j < W
    self_mask = kj == (qi + w)

    mask = win_mask[None, None, :, :] & (doc_q == doc_k) & val_k
    all_false = ~mask.any(dim=-1, keepdim=True)
    mask = mask | (all_false & self_mask[None, None, :, :])

    q_f = q_blk.permute(0, 2, 1, 3, 4).reshape(b * n_blk, h, w, dh)
    k_f = k_win.permute(0, 2, 1, 3, 4).reshape(b * n_blk, h, 2 * w, dh)
    v_f = v_win.permute(0, 2, 1, 3, 4).reshape(b * n_blk, h, 2 * w, dh)
    m_f = mask.reshape(b * n_blk, 1, w, 2 * w)

    out_f = F.scaled_dot_product_attention(q_f, k_f, v_f, attn_mask=m_f, is_causal=False)
    out = out_f.view(b, n_blk, h, w, dh).permute(0, 2, 1, 3, 4).reshape(b, h, t_pad, dh)
    return out[:, :, :t, :]


class SplineKAN7(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        init = torch.tensor(
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32
        )[:, None].repeat(1, width)
        self.coeff = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d, e, f, g, h_, i = self.coeff.to(x.dtype).unbind(0)
        z = x
        y = z * (a + b * z.relu() + c * (-z).relu())
        y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
        y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
        y = y + h_ * (z - 3.0).relu().square() + i * (-z - 3.0).relu().square()
        return y


class DenseFFN(nn.Module):
    def __init__(self, d: int, hidden: int, act_name: str = "splinekan", gated: bool = False) -> None:
        super().__init__()
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.act = SplineKAN7(hidden) if act_name == "splinekan" else None
        self.gate_proj = nn.Linear(d, 1, bias=False) if gated else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        h = self.act(h) if self.act is not None else F.relu(h).square()
        y = self.down(h)
        if self.gate_proj is not None:
            y = y * (2.0 * torch.sigmoid(self.gate_proj(x)).to(y.dtype))
        return y


class FineGrainedMoEV11(nn.Module):
    """MoE ultra-fino (p. ej. 128×160 top-6) + experto compartido con compuerta, SplineKAN7 y balanceo ponderado por idioma."""

    def __init__(
        self,
        d: int,
        num_experts: int,
        top_k: int,
        expert_dim: int,
        shared_dim: int,
        shared_gated: bool = True,
        act_name: str = "splinekan",
    ) -> None:
        super().__init__()
        self.d = d
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.shared_dim = shared_dim

        self.shared_ffn = (
            DenseFFN(d, shared_dim, act_name, gated=shared_gated) if shared_dim > 0 else None
        )
        self.expert_act = SplineKAN7(expert_dim) if act_name == "splinekan" else None

        self.router = nn.Linear(d, num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("last_load", torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32))

        self.w_up = nn.Parameter(torch.empty(num_experts, d, expert_dim))
        self.w_down = nn.Parameter(torch.empty(num_experts, expert_dim, d))

    def forward(
        self,
        x: torch.Tensor,
        router_row_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        out = self.shared_ffn(x) if self.shared_ffn is not None else torch.zeros_like(x)

        x_flat = x.reshape(-1, d)
        n_tok = x_flat.shape[0]
        raw_logits = self.router(x_flat).float()
        sel_scores = raw_logits + self.router_bias.float()
        _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)
        raw_top = torch.gather(raw_logits, dim=-1, index=top_idx)
        top_w = (float(self.top_k) * F.softmax(raw_top, dim=-1)).to(x.dtype)

        flat_exp = top_idx.reshape(-1)
        counts = torch.zeros(self.num_experts, device=x_flat.device, dtype=torch.int64)
        counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int64))

        if router_row_weights is not None:
            tw = router_row_weights.float().view(b, 1).expand(b, t).reshape(-1)
            tw_sum = tw.sum().clamp_min(1e-8)
            tw_exp = tw.unsqueeze(1).expand(n_tok, self.top_k).reshape(-1)
            w_counts = torch.zeros(self.num_experts, device=x_flat.device, dtype=torch.float32)
            w_counts.scatter_add_(0, flat_exp, tw_exp)
            load_frac = w_counts / (tw_sum * self.top_k)
            p_mean = (F.softmax(raw_logits, dim=-1) * tw.unsqueeze(-1)).sum(dim=0) / tw_sum
        else:
            load_frac = counts.float() / max(n_tok * self.top_k, 1)
            p_mean = F.softmax(raw_logits, dim=-1).mean(dim=0)

        if self.training:
            with torch.no_grad():
                self.last_load.copy_(load_frac)

        aux_bal = (p_mean * (self.num_experts * load_frac)).sum()

        use_grouped = (
            x_flat.is_cuda
            and hasattr(F, "grouped_mm")
            and (x_flat.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda"))
        )
        if use_grouped:
            flat_w = top_w.reshape(-1, 1)
            tok_ids = (
                torch.arange(n_tok, device=x_flat.device)
                .unsqueeze(1)
                .expand(n_tok, self.top_k)
                .reshape(-1)
            )
            order = torch.argsort(flat_exp, stable=False)
            sorted_tok = tok_ids[order]
            sorted_w = flat_w[order]
            offs = counts.cumsum(0, dtype=torch.int32)
            w_dtype = (
                torch.get_autocast_dtype("cuda")
                if torch.is_autocast_enabled("cuda")
                else x_flat.dtype
            )
            inp = x_flat.index_select(0, sorted_tok).to(w_dtype)
            h = F.grouped_mm(inp, self.w_up.to(w_dtype), offs=offs, out_dtype=w_dtype)
            h = (self.expert_act(h) if self.expert_act is not None else F.relu(h).square()).to(w_dtype)
            y = (
                F.grouped_mm(h, self.w_down.to(w_dtype), offs=offs, out_dtype=w_dtype)
                * sorted_w.to(w_dtype)
            )
            routed_flat = torch.zeros_like(x_flat)
            routed_flat.index_add_(0, sorted_tok, y.to(x_flat.dtype))
        else:
            routed_flat = self._dispatch_experts_loop(x_flat, flat_exp, top_w, counts)
        return out + routed_flat.view(b, t, d), aux_bal

    @torch.compiler.disable
    def _dispatch_experts_loop(
        self,
        x_flat: torch.Tensor,
        flat_exp: torch.Tensor,
        top_w: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        n_tok = x_flat.shape[0]
        flat_w = top_w.reshape(-1, 1)
        tok_ids = (
            torch.arange(n_tok, device=x_flat.device)
            .unsqueeze(1)
            .expand(n_tok, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = tok_ids[order]
        sorted_w = flat_w[order]
        offsets = counts.cumsum(0).tolist()
        routed_flat = torch.zeros_like(x_flat)
        start = 0
        for e_id, end in enumerate(offsets):
            if end <= start:
                continue
            sel_tok = sorted_tok[start:end]
            inp_e = x_flat.index_select(0, sel_tok)
            h_e = inp_e @ self.w_up[e_id].to(inp_e.dtype)
            h_e = self.expert_act(h_e) if self.expert_act is not None else F.relu(h_e).square()
            y_e = (h_e @ self.w_down[e_id].to(inp_e.dtype)) * sorted_w[start:end]
            routed_flat.index_add_(0, sel_tok, y_e)
            start = end
        return routed_flat

    @torch.no_grad()
    def update_router_bias(self, gamma: float = 0.005) -> None:
        target = 1.0 / self.num_experts
        delta = torch.sign(target - self.last_load)
        self.router_bias.add_(delta, alpha=gamma).clamp_(-4.0, 4.0)


class MHCConnect(nn.Module):
    """DeepSeek mHC: mezcla de N streams residuales en el politopo de Birkhoff (Sinkhorn-Knopp)."""

    def __init__(self, d: int, n_streams: int = 4, sinkhorn_iters: int = 5, eps: float = 1e-6) -> None:
        super().__init__()
        self.d = d
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self.proj = nn.Linear(n_streams * d, 2 * n_streams + n_streams * n_streams, bias=False)
        self.alpha_pre = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.alpha_post = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.alpha_res = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        self.b_pre = nn.Parameter(torch.zeros(n_streams, dtype=torch.float32))
        self.b_post = nn.Parameter(torch.zeros(n_streams, dtype=torch.float32))
        self.b_res = nn.Parameter(torch.eye(n_streams, dtype=torch.float32) * 4.0)

    def pre_and_weights(self, x_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, n, d = x_s.shape
        z = rms_norm(x_s, self.eps).reshape(b, t, n * d)
        raw = self.proj(z).float()
        l_pre, l_post, l_res = raw.split((n, n, n * n), dim=-1)
        h_pre = F.softmax(self.alpha_pre.float() * l_pre + self.b_pre.float(), dim=-1)
        h_post = 2.0 * torch.sigmoid(self.alpha_post.float() * l_post + self.b_post.float())
        h_res = sinkhorn_knopp_log(
            self.alpha_res.float() * l_res.view(b, t, n, n) + self.b_res.float(),
            iters=self.sinkhorn_iters,
        )
        x_in = (h_pre.to(x_s.dtype).unsqueeze(-1) * x_s).sum(dim=-2)
        return x_in, h_post.to(x_s.dtype), h_res.to(x_s.dtype)

    @staticmethod
    def combine(x_s: torch.Tensor, y: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if x_s.size(-2) == 4:
            x0, x1, x2, x3 = x_s.unbind(-2)
            r0 = (
                h_res[..., 0, 0:1] * x0
                + h_res[..., 0, 1:2] * x1
                + h_res[..., 0, 2:3] * x2
                + h_res[..., 0, 3:4] * x3
                + h_post[..., 0:1] * y
            )
            r1 = (
                h_res[..., 1, 0:1] * x0
                + h_res[..., 1, 1:2] * x1
                + h_res[..., 1, 2:3] * x2
                + h_res[..., 1, 3:4] * x3
                + h_post[..., 1:2] * y
            )
            r2 = (
                h_res[..., 2, 0:1] * x0
                + h_res[..., 2, 1:2] * x1
                + h_res[..., 2, 2:3] * x2
                + h_res[..., 2, 3:4] * x3
                + h_post[..., 2:3] * y
            )
            r3 = (
                h_res[..., 3, 0:1] * x0
                + h_res[..., 3, 1:2] * x1
                + h_res[..., 3, 2:3] * x2
                + h_res[..., 3, 3:4] * x3
                + h_post[..., 3:4] * y
            )
            return torch.stack((r0, r1, r2, r3), dim=-2)
        x_mix = torch.einsum("btij,btjd->btid", h_res, x_s)
        return x_mix + h_post.unsqueeze(-1) * y.unsqueeze(-2)


class EngramV11Module(nn.Module):
    """DeepSeek Engram coprimo multi-profundidad con dropout tensorial acoplado a época y Conv1d causal."""

    def __init__(self, cfg: Sub1V11Config) -> None:
        super().__init__()
        self.d = cfg.hidden_size
        self.eos_id = cfg.eos_token_id
        self.edim = cfg.engram_dim
        self.b2 = cfg.engram_buckets_2g
        self.b3 = cfg.engram_buckets_3g
        self.b4 = cfg.engram_buckets_4g
        self.bs = cfg.engram_buckets_skip
        self.br2 = cfg.engram_raw_2g
        self.br3 = cfg.engram_raw_3g
        self.conv_k = cfg.engram_conv_kernel

        self.t2_a = nn.Embedding(self.b2, self.edim)
        self.t2_b = nn.Embedding(self.b2, self.edim)
        self.t3_a = nn.Embedding(self.b3, self.edim)
        self.t3_b = nn.Embedding(self.b3, self.edim)
        self.ts_a = nn.Embedding(self.bs, self.edim)
        self.ts_b = nn.Embedding(self.bs, self.edim)
        n_tables = 6

        if self.b4 > 0:
            self.t4_a = nn.Embedding(self.b4, self.edim)
            self.t4_b = nn.Embedding(self.b4, self.edim)
            n_tables += 2
        else:
            self.t4_a = None
            self.t4_b = None

        if self.br2 > 0:
            self.tr2 = nn.Embedding(self.br2, self.edim)
            n_tables += 1
        else:
            self.tr2 = None

        if self.br3 > 0:
            self.tr3 = nn.Embedding(self.br3, self.edim)
            n_tables += 1
        else:
            self.tr3 = None

        cat_dim = n_tables * self.edim
        self.w_k = nn.Linear(cat_dim, self.d, bias=False)
        self.w_v = nn.Linear(cat_dim, self.d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))
        self.dw_weight = (
            nn.Parameter(torch.zeros(self.conv_k, self.d)) if self.conv_k > 1 else None
        )

    def forward(
        self,
        h: torch.Tensor,
        canon_ids: torch.Tensor,
        raw_ids: torch.Tensor,
        doc_id: torch.Tensor,
        lex_drop_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eos = self.eos_id
        seq_len = raw_ids.size(1)
        not_eos = raw_ids.ne(eos)

        c0 = canon_ids.to(torch.int64)
        if seq_len > 1:
            c1 = F.pad(c0[:, :-1], (1, 0), value=eos)
            v1 = not_eos & F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & F.pad(not_eos[:, :-1], (1, 0), value=False)
        else:
            c1 = torch.full_like(c0, eos)
            v1 = torch.zeros_like(not_eos)

        if seq_len > 2:
            c2 = F.pad(c0[:, :-2], (2, 0), value=eos)
            v2 = v1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False) & F.pad(not_eos[:, :-2], (2, 0), value=False)
        else:
            c2 = torch.full_like(c0, eos)
            v2 = torch.zeros_like(not_eos)

        h2a = ((c1 * 1_000_003) ^ (c0 * 92_821 + 17)) % self.b2
        h2b = ((c1 * 2_654_435_761) ^ (c0 * 64_513 + 31337)) % self.b2
        h3a = ((c2 * 1_000_033) ^ (c1 * 193_496_63) ^ (c0 * 83_492_791)) % self.b3
        h3b = ((c2 * 3_245_284_3) ^ (c1 * 499_796_87) ^ (c0 * 15_485_863)) % self.b3
        hsa = ((c2 * 738_560_93) ^ (c0 * 19_349_663 + 997)) % self.bs
        hsb = ((c2 * 83_492_791) ^ (c0 * 1_299_709 + 4219)) % self.bs

        m1 = v1.unsqueeze(-1).to(h.dtype)
        m2 = v2.unsqueeze(-1).to(h.dtype)

        feats = [
            self.t2_a(h2a).to(h.dtype) * m1,
            self.t2_b(h2b).to(h.dtype) * m1,
            self.t3_a(h3a).to(h.dtype) * m2,
            self.t3_b(h3b).to(h.dtype) * m2,
            self.ts_a(hsa).to(h.dtype) * m2,
            self.ts_b(hsb).to(h.dtype) * m2,
        ]

        if self.t4_a is not None and self.t4_b is not None:
            if seq_len > 3:
                c3 = F.pad(c0[:, :-3], (3, 0), value=eos)
                v3 = v2 & F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False) & F.pad(not_eos[:, :-3], (3, 0), value=False)
            else:
                c3 = torch.full_like(c0, eos)
                v3 = torch.zeros_like(not_eos)
            m3 = v3.unsqueeze(-1).to(h.dtype)
            h4a = ((c3 * 49_979_687) ^ (c2 * 15_485_863) ^ (c1 * 1_299_709) ^ (c0 * 92_821 + 53)) % self.b4
            h4b = ((c3 * 83_492_791) ^ (c2 * 32_452_843) ^ (c1 * 64_513) ^ (c0 * 1_000_003 + 7919)) % self.b4
            feats.append(self.t4_a(h4a).to(h.dtype) * m3)
            feats.append(self.t4_b(h4b).to(h.dtype) * m3)

        if self.tr2 is not None or self.tr3 is not None:
            r0 = raw_ids.to(torch.int64)
            r1 = F.pad(r0[:, :-1], (1, 0), value=eos) if seq_len > 1 else torch.full_like(r0, eos)
            if self.tr2 is not None:
                hr2 = ((r1 * 2_654_435_761) ^ (r0 * 1_000_003 + 131)) % self.br2
                feats.append(self.tr2(hr2).to(h.dtype) * m1)
            if self.tr3 is not None:
                r2 = F.pad(r0[:, :-2], (2, 0), value=eos) if seq_len > 2 else torch.full_like(r0, eos)
                hr3 = ((r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 97)) % self.br3
                feats.append(self.tr3(hr3).to(h.dtype) * m2)

        e_cat = rms_norm(torch.cat(feats, dim=-1))
        e_cat = tensor_dropout(e_cat, lex_drop_p, self.training)
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)

        dot = (rms_norm(h).float() * rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(h.dtype)
        gv = alpha * v_t
        if self.dw_weight is not None:
            gv = gv + F.silu(causal_doc_dwconv(gv, self.dw_weight, doc_id))
        return h + gv * m1


class EngramLogitHead(nn.Module):
    """Cabeza bilineal directa Engram-to-Logits: añade +64 dims de rango léxico/morfológico directo sobre los 16.384 logits."""

    def __init__(self, cfg: Sub1V11Config) -> None:
        super().__init__()
        self.eos_id = cfg.eos_token_id
        self.r_log = cfg.engram_logit_dim
        self.tdim = cfg.engram_logit_table_dim
        self.eps = cfg.rms_norm_eps

        primes_big = (131071, 131063, 131059, 131041, 131023, 131011)
        primes_small = (251, 241, 239, 233, 229, 227)
        self.mods = (
            primes_small
            if cfg.engram_logit_buckets <= 512
            else tuple(min(p, cfg.engram_logit_buckets) for p in primes_big)
        )
        self.tables = nn.ModuleList(nn.Embedding(m, self.tdim) for m in self.mods)
        self.e_proj = nn.Linear(len(self.mods) * self.tdim, self.r_log, bias=False)
        self.ctx_gate = nn.Linear(cfg.hidden_size, self.r_log, bias=False)
        self.u_vocab = nn.Linear(self.r_log, cfg.vocab_size, bias=False)

    def forward(
        self,
        h_final: torch.Tensor,
        raw_ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf3_ids: torch.Tensor,
        suf4_ids: torch.Tensor,
        doc_id: torch.Tensor,
        lex_drop_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eos = self.eos_id
        t = raw_ids.size(1)
        not_eos = raw_ids.ne(eos)
        same1 = (
            F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & not_eos
            if t > 1
            else torch.zeros_like(not_eos)
        )
        same2 = (
            same1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False)
            if t > 2
            else torch.zeros_like(not_eos)
        )

        r0 = raw_ids.to(torch.int64)
        c0 = canon_ids.to(torch.int64)
        s3 = suf3_ids.to(torch.int64)
        s4 = suf4_ids.to(torch.int64)

        r1 = F.pad(r0[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(r0, eos)
        r2 = F.pad(r0[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(r0, eos)
        c1 = F.pad(c0[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(c0, eos)
        c2 = F.pad(c0[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(c0, eos)
        s3_p1 = F.pad(s3[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s3, eos)
        s4_p1 = F.pad(s4[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s4, eos)

        hashes = (
            (r1 * 2_654_435_761) ^ (r0 * 1_000_003 + 19),
            (r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 37),
            (c1 * 1_000_033) ^ (c0 * 92_821 + 71),
            (c2 * 32_452_843) ^ (c1 * 49_979_687) ^ (c0 * 15_485_863 + 113),
            (s3_p1 * 49_979_687) ^ (s3 * 92_821 + 191),
            (s4_p1 * 83_492_791) ^ (s4 * 64_513 + 313),
        )
        m1 = same1.unsqueeze(-1).to(h_final.dtype)
        m2 = same2.unsqueeze(-1).to(h_final.dtype)
        masks = (m1, m2, m1, m2, m1, m1)

        parts = [
            tbl(h_idx % mod).to(h_final.dtype) * mk
            for tbl, mod, h_idx, mk in zip(self.tables, self.mods, hashes, masks)
        ]
        e_cat = rms_norm(torch.cat(parts, dim=-1), self.eps)
        e_cat = tensor_dropout(e_cat, lex_drop_p, self.training)
        e_low = rms_norm(self.e_proj(e_cat), self.eps)
        gate = (2.0 * torch.sigmoid(self.ctx_gate(h_final) - 1.5)).to(h_final.dtype)
        return self.u_vocab(e_low * gate).float()


class Sub1V11Block(nn.Module):
    def __init__(self, cfg: Sub1V11Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.xsa = cfg.xsa
        self.use_v_res = cfg.value_residual and (layer_idx > 0)
        self.is_global = (cfg.swa_window <= 0) or (layer_idx in cfg.global_attn_layers)
        self.swa_window = 0 if self.is_global else cfg.swa_window
        self.mhc_streams = cfg.mhc_streams

        if self.mhc_streams > 1:
            self.mhc_attn: MHCConnect | None = MHCConnect(
                self.d, n_streams=self.mhc_streams, sinkhorn_iters=cfg.mhc_sinkhorn_iters, eps=self.eps
            )
            self.mhc_mlp: MHCConnect | None = MHCConnect(
                self.d, n_streams=self.mhc_streams, sinkhorn_iters=cfg.mhc_sinkhorn_iters, eps=self.eps
            )
        else:
            self.mhc_attn = None
            self.mhc_mlp = None

        if cfg.canon_conv_kernel > 1:
            w_a = torch.zeros(cfg.canon_conv_kernel, self.d)
            w_a[0] = 1.0
            w_c = torch.zeros(cfg.canon_conv_kernel, self.d)
            w_c[0] = 1.0
            self.canon_a = nn.Parameter(w_a)
            self.canon_c = nn.Parameter(w_c)
        else:
            self.canon_a = None
            self.canon_c = None

        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.d, self.q_dim, bias=False)
        self.k_proj = nn.Linear(self.d, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.d, bias=False)

        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), cfg.init_attn_gain))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if cfg.head_gate else None
        self.v_res_logit = (
            nn.Parameter(torch.full((self.kv_heads, 1, 1), -1.73)) if self.use_v_res else None
        )

        if cfg.ple_dim > 0 and layer_idx > 0:
            self.ple_emb = nn.Embedding(cfg.vocab_size, cfg.ple_dim)
            self.ple_proj = nn.Linear(cfg.ple_dim, self.d, bias=False)
            self.ple_gate = nn.Linear(self.d, 1, bias=False)
        else:
            self.ple_emb = None
            self.ple_proj = None
            self.ple_gate = None

        if cfg.num_experts > 0 and layer_idx in cfg.moe_layers:
            self.mlp: nn.Module = FineGrainedMoEV11(
                d=self.d,
                num_experts=cfg.num_experts,
                top_k=cfg.experts_per_token,
                expert_dim=cfg.moe_expert_dim,
                shared_dim=cfg.moe_shared_dim,
                shared_gated=cfg.moe_shared_gated,
                act_name=cfg.ffn_act,
            )
            self.is_moe = True
        else:
            self.mlp = DenseFFN(self.d, cfg.intermediate_size, act_name=cfg.ffn_act)
            self.is_moe = False

    def forward(
        self,
        x_s: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_id: torch.Tensor,
        raw_ids: torch.Tensor,
        v0: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        pad_keep: torch.Tensor | None = None,
        router_row_weights: torch.Tensor | None = None,
        lex_drop_p: torch.Tensor | None = None,
        resid_drop_p: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Sub-capa Atención (mHC o residual estándar)
        if self.mhc_attn is not None:
            x_in, h_post_a, h_res_a = self.mhc_attn.pre_and_weights(x_s)
        else:
            x_in = x_s
            h_post_a = h_res_a = None

        b, t, _ = x_in.shape
        if self.ple_emb is not None and self.ple_proj is not None and self.ple_gate is not None:
            ple_raw = tensor_dropout(self.ple_emb(raw_ids).to(x_in.dtype), lex_drop_p, self.training)
            ple_vec = rms_norm(self.ple_proj(rms_norm(ple_raw, self.eps)), self.eps)
            x_in = x_in + ple_vec * torch.sigmoid(self.ple_gate(x_in) - 2.0)

        z = rms_norm(x_in, self.eps)
        if self.canon_a is not None:
            z = causal_doc_dwconv(z, self.canon_a, doc_id)

        q = self.q_proj(z).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(z).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = apply_rope_qknorm(q, cos, sin, self.eps) * self.gain.to(q.dtype)
        k = apply_rope_qknorm(k, cos, sin, self.eps)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_att = k.repeat_interleave(rep, dim=1)
            v_att = v.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k, v

        if self.swa_window > 0:
            a = block_chunked_swa_sdpa(
                q, k_att, v_att, doc_id=doc_id, window=self.swa_window,
                pad_keep=pad_keep, dense_fallback_mask=attn_mask,
            )
        elif attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)

        if self.xsa:
            u = F.normalize(v_att.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(dim=-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            g = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * torch.sigmoid(g)).unsqueeze(-1)

        y_attn = tensor_dropout(self.o_proj(a.reshape(b, t, self.q_dim)), resid_drop_p, self.training)
        if self.mhc_attn is not None and h_post_a is not None and h_res_a is not None:
            x_s = MHCConnect.combine(x_s, y_attn, h_post_a, h_res_a)
        else:
            x_s = x_in + y_attn

        # 2. Sub-capa MoE / FFN (mHC o residual estándar)
        if self.mhc_mlp is not None:
            xm_in, h_post_m, h_res_m = self.mhc_mlp.pre_and_weights(x_s)
        else:
            xm_in = x_s
            h_post_m = h_res_m = None

        zn = rms_norm(xm_in, self.eps)
        if self.canon_c is not None:
            zn = causal_doc_dwconv(zn, self.canon_c, doc_id)
        if self.is_moe:
            f_out, aux_bal = self.mlp(zn, router_row_weights=router_row_weights)
        else:
            f_out = self.mlp(zn)
            aux_bal = xm_in.new_zeros((), dtype=torch.float32)

        f_out = tensor_dropout(f_out, resid_drop_p, self.training)
        if self.mhc_mlp is not None and h_post_m is not None and h_res_m is not None:
            x_s = MHCConnect.combine(x_s, f_out, h_post_m, h_res_m)
        else:
            x_s = xm_in + f_out
        return x_s, v0_out, aux_bal


class Sub1V11ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = Sub1V11Config
    _supports_sdpa = True

    def __init__(self, config: Sub1V11Config) -> None:
        super().__init__(config)
        self.cfg = config
        d = config.hidden_size
        self.d = d
        self.eps = config.rms_norm_eps

        self.tokens = nn.Embedding(config.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if config.lag2 else None

        # Mapas deterministas del tokenizador UTF-8 ByteLevel (persistentes en safetensors)
        self.register_buffer("canon_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)
        self.register_buffer("suf3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)
        self.register_buffer("pre3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)
        self.register_buffer("suf4_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)

        # MorphEmbed neuronal en capa 0 (comparte representaciones de sufijos/prefijos entre idiomas aglutinantes)
        if config.morph_dim > 0:
            self.morph_suf3 = nn.Embedding(config.vocab_size, config.morph_dim)
            self.morph_pre3 = nn.Embedding(config.vocab_size, config.morph_dim)
            self.morph_suf4 = nn.Embedding(config.vocab_size, config.morph_dim)
            self.morph_proj = nn.Linear(3 * config.morph_dim, d, bias=False)
            self.morph_gate = nn.Linear(d, 1, bias=False)
        else:
            self.morph_suf3 = self.morph_pre3 = self.morph_suf4 = None
            self.morph_proj = self.morph_gate = None

        # Capa 0: lex_v6 (10 tablas coprimas 262k×96 UTF-8 ByteLevel)
        if config.lex_v6_tables > 0:
            primes_big = (262139, 262133, 262127, 262121, 262111, 262109, 262099, 262097, 262087, 262079)
            primes_small = (251, 241, 239, 233, 229, 227, 223, 211, 199, 197)
            mods = (
                primes_small[: config.lex_v6_tables]
                if config.lex_v6_buckets <= 512
                else tuple(min(p, config.lex_v6_buckets) for p in primes_big[: config.lex_v6_tables])
            )
            self.lex_v6_mods = mods
            self.lex_v6_embs = nn.ModuleList(nn.Embedding(m, config.lex_v6_dim) for m in mods)
            self.lex_v6_proj = nn.Linear(config.lex_v6_tables * config.lex_v6_dim, d, bias=False)
            self.lex_v6_gates = nn.Linear(d, config.lex_v6_tables, bias=False)
        else:
            self.lex_v6_mods = ()
            self.lex_v6_embs = nn.ModuleList()
            self.lex_v6_proj = None
            self.lex_v6_gates = None

        # ROSA-0 (capa 0, hasta 16-grama) y ROSA-2 (capa media, contextual h_{j+1} hasta 8-grama)
        if config.rosa_layer0:
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
            self.rosa_gate = None

        self.rosa_mid_idx = config.rosa_mid_layer if (0 < config.rosa_mid_layer < config.num_hidden_layers) else -1
        if self.rosa_mid_idx > 0:
            self.rosa2_scale = nn.Parameter(torch.zeros(d))
            self.rosa2_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa2_scale = None
            self.rosa2_gate = None

        self.layers = nn.ModuleList(Sub1V11Block(config, i) for i in range(config.num_hidden_layers))
        self.n_eff_layers = config.num_hidden_layers

        if config.mhc_streams > 1:
            self.mhc_out_weights = nn.Parameter(torch.zeros(config.mhc_streams, dtype=torch.float32))
        else:
            self.mhc_out_weights = None

        # Moonshot Block-AttnRes (atención softmax en profundidad sobre bloques de capas, 0 sobrecoste de ancho)
        self.attnres_blk = int(config.attnres_block_size) if (config.attnres_block_size > 0 and config.mhc_streams <= 1) else 0
        if self.attnres_blk > 0:
            self.attnres_q = nn.Parameter(torch.zeros(self.n_eff_layers + 1, d, dtype=torch.float32))
        else:
            self.attnres_q = None

        self.readout_weights = (
            nn.Parameter(torch.zeros(self.n_eff_layers)) if config.readout_skip else None
        )

        self.engram_layer_set = set(config.engram_layers) if config.engram_enabled else set()
        self.engrams = nn.ModuleDict(
            {str(l): EngramV11Module(config) for l in sorted(self.engram_layer_set)}
        )
        self.post_engram = (
            EngramV11Module(config)
            if (config.engram_enabled and config.engram_post_backbone)
            else None
        )

        self.head = nn.Linear(d, config.vocab_size, bias=False)
        self.engram_logit_head = (
            EngramLogitHead(config) if config.engram_logit_dim > 0 else None
        )
        if config.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))
        else:
            self.calib_a = None
            self.calib_b = None

        # Salida adaptativa de 11 ramas: [gen, ptr_0..ptr_{H-1}, 1g..4g, 5..16g+skip, (canon_1..3g)]
        ph = config.pointer_heads
        pd = config.pointer_dim
        self.ph = ph
        self.pd = pd
        self.use_ind_head = bool(config.pointer_induction_head and ph >= 4)
        self.n_suf_branches = 6 if config.canon_suffix_branch else 5
        self.n_branches = 1 + ph + self.n_suf_branches

        if ph > 0:
            self.ptr_proj = nn.Linear(d, 3 * ph * pd, bias=False)
            if ph >= 4:
                self.ptr_mid_proj = nn.Linear(d, 3 * pd, bias=False)
            elif ph >= 2:
                self.ptr_mid_proj = nn.Linear(d, 2 * pd, bias=False)
            else:
                self.ptr_mid_proj = None
            self.ptr_log_temp = nn.Parameter(torch.zeros(ph, dtype=torch.float32))
            self.ptr_dist_bias = nn.Parameter(torch.zeros(ph, config.pointer_dist_buckets, dtype=torch.float32))
            self.ptr_freq_scale = nn.Parameter(torch.zeros(ph, dtype=torch.float32))
            self.ptr_lex_bias = nn.Parameter(torch.zeros(ph, 3, dtype=torch.float32))
        else:
            self.ptr_proj = None
            self.ptr_mid_proj = None

        self.suf_recency = nn.Parameter(
            torch.full((self.n_suf_branches,), math.log(math.expm1(0.5)), dtype=torch.float32)
        )
        self.suf_discount_logit = nn.Parameter(torch.full((self.n_suf_branches,), -2.5, dtype=torch.float32))
        self.suf_long_log_w = nn.Parameter(torch.tensor([1.5, 3.0, 4.5, 6.0, 0.0], dtype=torch.float32))
        self.suf_canon_log_w = (
            nn.Parameter(torch.tensor([0.0, 2.0, 4.0], dtype=torch.float32))
            if config.canon_suffix_branch
            else None
        )
        self.out_gate = nn.Linear(d, self.n_branches, bias=False)
        self.suf_stat_gate = nn.Linear(14, self.n_branches, bias=False)

        self._buf_device: torch.device | None = None
        self._buf_len: int = 0
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._tri: torch.Tensor | None = None
        self._dist_mat: torch.Tensor | None = None
        self._dist_buckets: torch.Tensor | None = None
        self._router_bias_init: torch.Tensor | None = None

        self.post_init()
        self._apply_custom_init()

    def _ensure_buffers(self, seq_len: int, device: torch.device) -> None:
        if self._cos is not None and self._buf_device == device and seq_len <= self._buf_len:
            return
        max_len = max(seq_len, self.cfg.max_position_embeddings)
        pos = torch.arange(max_len, device=device, dtype=torch.float32)
        half = self.cfg.head_dim // 2
        phase = pos[:, None] * (self.cfg.rope_theta ** (-torch.arange(half, device=device, dtype=torch.float32) / half))
        self._cos = phase.cos()[None, None]
        self._sin = phase.sin()[None, None]
        self._tri = torch.ones(max_len, max_len, device=device, dtype=torch.bool).tril()
        dist_m = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        self._dist_mat = dist_m

        nb = self.cfg.pointer_dist_buckets
        dist_l = dist_m.long()
        exact = min(8, nb)
        if nb <= exact:
            buckets = dist_l.clamp(max=nb - 1)
        else:
            max_d = max(exact + 1, max_len - 1)
            ratio = torch.log(dist_l.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
            far = exact + (ratio * (nb - exact - 1)).long()
            buckets = torch.where(dist_l < exact, dist_l, far.clamp(max=nb - 1))
        self._dist_buckets = buckets

        init_b = [0.0] + [-2.2] * self.ph + [-3.2, -2.6, -2.2, -1.8, -1.8] + ([-2.8] if self.cfg.canon_suffix_branch else [])
        self._router_bias_init = torch.tensor(init_b, device=device, dtype=torch.float32)
        self._buf_device = device
        self._buf_len = max_len

    def _apply_custom_init(self) -> None:
        res_std = 0.02 / math.sqrt(2.0 * max(self.n_eff_layers, 1))
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, FineGrainedMoEV11):
                nn.init.normal_(m.w_up, mean=0.0, std=0.02)
                nn.init.normal_(m.w_down, mean=0.0, std=res_std)
                nn.init.normal_(m.router.weight, mean=0.0, std=0.01)

        for tbl in self.lex_v6_embs:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.01)
        if self.lex_v6_gates is not None:
            nn.init.zeros_(self.lex_v6_gates.weight)
        if self.morph_gate is not None:
            nn.init.zeros_(self.morph_gate.weight)
        if self.rosa_gate is not None:
            nn.init.zeros_(self.rosa_gate.weight)
        if self.rosa2_gate is not None:
            nn.init.zeros_(self.rosa2_gate.weight)

        for blk in self.layers:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=res_std)
            if blk.mhc_attn is not None:
                nn.init.normal_(blk.mhc_attn.proj.weight, mean=0.0, std=0.01)
            if blk.mhc_mlp is not None:
                nn.init.normal_(blk.mhc_mlp.proj.weight, mean=0.0, std=0.01)
            if isinstance(blk.mlp, DenseFFN):
                nn.init.normal_(blk.mlp.down.weight, mean=0.0, std=res_std)
                if blk.mlp.gate_proj is not None:
                    nn.init.zeros_(blk.mlp.gate_proj.weight)
            elif isinstance(blk.mlp, FineGrainedMoEV11) and blk.mlp.shared_ffn is not None:
                nn.init.normal_(blk.mlp.shared_ffn.down.weight, mean=0.0, std=res_std)
                if blk.mlp.shared_ffn.gate_proj is not None:
                    nn.init.zeros_(blk.mlp.shared_ffn.gate_proj.weight)
            if blk.ple_gate is not None:
                nn.init.zeros_(blk.ple_gate.weight)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.007)
        if self.engram_logit_head is not None:
            for tbl in self.engram_logit_head.tables:
                nn.init.normal_(tbl.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.engram_logit_head.u_vocab.weight, mean=0.0, std=0.004)
            nn.init.zeros_(self.engram_logit_head.ctx_gate.weight)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.zeros_(self.suf_stat_gate.weight)

    def set_lex_maps(
        self,
        canon_map: torch.Tensor,
        suf3_map: torch.Tensor,
        pre3_map: torch.Tensor,
        suf4_map: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            self.canon_map.copy_(canon_map.to(self.canon_map.device, dtype=torch.int32))
            self.suf3_map.copy_(suf3_map.to(self.suf3_map.device, dtype=torch.int32))
            self.pre3_map.copy_(pre3_map.to(self.pre3_map.device, dtype=torch.int32))
            self.suf4_map.copy_(suf4_map.to(self.suf4_map.device, dtype=torch.int32))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.head

    @torch.no_grad()
    def update_moe_biases(self, gamma: float = 0.005) -> None:
        for blk in self.layers:
            if isinstance(blk.mlp, FineGrainedMoEV11):
                blk.mlp.update_router_bias(gamma=gamma)

    @staticmethod
    def _shift_diag_k(m: torch.Tensor, k: int) -> torch.Tensor:
        t = m.size(1)
        out = torch.zeros_like(m)
        if t > k:
            out[:, k:, k:] = m[:, :-k, :-k]
        return out

    def _causal_suffix_masks(self, ids: torch.Tensor, allowed: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Doubling exacto O(4·T²) hasta 16-gramas estrictamente causales e intra-documento."""
        t = ids.size(1)
        assert self._tri is not None
        strict_prev = allowed & self._tri[:t, :t].tril(diagonal=-1)
        eq0 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        d1 = strict_prev & self._shift_diag_k(allowed, 1)
        d2 = d1 & self._shift_diag_k(d1, 1)
        d4 = d2 & self._shift_diag_k(d2, 2)
        d8 = d4 & self._shift_diag_k(d4, 4)

        m1 = eq0
        m2 = m1 & self._shift_diag_k(m1, 1) & d1
        m3 = m2 & self._shift_diag_k(m1, 2) & d2
        m4 = m2 & self._shift_diag_k(m2, 2) & d2
        m5 = m4 & self._shift_diag_k(m1, 4) & d4
        m8 = m4 & self._shift_diag_k(m4, 4) & d4
        m12 = m8 & self._shift_diag_k(m4, 8) & d8
        m16 = m8 & self._shift_diag_k(m8, 8) & d8
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return eq0, d1, d2, strict_prev, m1, m2, m3, m4, m5, m8, m12, m16, cont_toks

    def _rosa0_inject(
        self, ids: torch.Tensor, x_emb: torch.Tensor, precomp: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        _, _, _, _, _, m2, m3, m4, m5, m8, m12, m16, cont_toks = precomp
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        prio = (
            m16.long() * (7 * stride + pos_idx)
            + (m12 & ~m16).long() * (6 * stride + pos_idx)
            + (m8 & ~m12).long() * (5 * stride + pos_idx)
            + (m5 & ~m8).long() * (4 * stride + pos_idx)
            + (m4 & ~m5).long() * (3 * stride + pos_idx)
            + (m3 & ~m4).long() * (2 * stride + pos_idx)
            + (m2 & ~m3).long() * (1 * stride + pos_idx)
        )
        best_val, best_j = prio.max(dim=-1)
        has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        safe_j = torch.where(best_val > 0, best_j, torch.zeros_like(best_j))
        pred_tok = torch.where(best_val > 0, cont_toks.gather(-1, safe_j), torch.zeros_like(safe_j))
        rosa_emb = rms_norm(self.tokens(pred_tok).to(x_emb.dtype), self.eps)
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa2_inject(
        self,
        h: torch.Tensor,
        canon_ids: torch.Tensor,
        precomp: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        _, d1, _, strict_prev, _, m2, m3, m4, _, m8, _, _, _ = precomp
        b, t, d = h.shape
        ceq0 = (canon_ids[:, :, None] == canon_ids[:, None, :]) & strict_prev
        cm2 = ceq0 & self._shift_diag_k(ceq0, 1) & d1
        cm3 = cm2 & self._shift_diag_k(cm2, 1) & d1

        pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        prio = (
            m8.long() * (6 * stride + pos_idx)
            + (m4 & ~m8).long() * (5 * stride + pos_idx)
            + (m3 & ~m4).long() * (4 * stride + pos_idx)
            + (cm3 & ~m3).long() * (3 * stride + pos_idx)
            + (m2 & ~m3).long() * (2 * stride + pos_idx)
            + (cm2 & ~m2).long() * (1 * stride + pos_idx)
        )
        best_val, best_j = prio.max(dim=-1)
        has_r2 = (best_val > 0).unsqueeze(-1).to(h.dtype)
        t_idx = torch.arange(t, device=h.device, dtype=torch.long).unsqueeze(0).expand(b, t)
        next_j = torch.where(best_val > 0, best_j + 1, t_idx)
        h_next = rms_norm(h.gather(1, next_j.unsqueeze(-1).expand(b, t, d)), self.eps)
        gate = torch.sigmoid(self.rosa2_gate(h) - 1.5).to(h.dtype)
        return h + (self.rosa2_scale.to(h.dtype) * gate * has_r2) * h_next

    def _suffix_branches(
        self,
        ids: torch.Tensor,
        canon_ids: torch.Tensor,
        precomp: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, t = ids.shape
        eq0, d1, d2, strict_prev, m1, m2, m3, m4, m5, m8, m12, m16, cont_toks = precomp
        m_skip = m1 & self._shift_diag_k(eq0, 2) & d2

        assert self._dist_mat is not None
        dist_m = self._dist_mat[:t, :t]
        dist_norm = dist_m / float(max(1, self.cfg.max_position_embeddings))
        decays = F.softplus(self.suf_recency.float())
        discounts = 0.85 * torch.sigmoid(self.suf_discount_logit.float())
        ow = self.suf_long_log_w.float().clamp(-4.0, 12.0).exp()

        raw_list = [
            m1.float(),
            m2.float(),
            m3.float(),
            m4.float(),
            (
                ow[0] * (m5 & ~m8).float()
                + ow[1] * (m8 & ~m12).float()
                + ow[2] * (m12 & ~m16).float()
                + ow[3] * m16.float()
                + ow[4] * (m_skip & ~m3).float()
            ),
        ]
        if self.cfg.canon_suffix_branch and self.suf_canon_log_w is not None:
            ceq0 = (canon_ids[:, :, None] == canon_ids[:, None, :]) & strict_prev
            cm2_all = ceq0 & self._shift_diag_k(ceq0, 1) & d1
            cm3_all = cm2_all & self._shift_diag_k(cm2_all, 1) & d1
            cm1 = ceq0 & ~m1
            cm2 = cm2_all & ~m2
            cm3 = cm3_all & ~m3
            cw = self.suf_canon_log_w.float().clamp(-4.0, 12.0).exp()
            raw_list.append(cw[0] * cm1.float() + cw[1] * cm2.float() + cw[2] * cm3.float())

        k_sel = min(24, t)
        norm_list = []
        tok_list = []
        has_list = []
        div_stats = []
        ent_stats = []
        conc1 = torch.zeros((b, t), device=ids.device, dtype=torch.float32)
        conc2 = torch.zeros((b, t), device=ids.device, dtype=torch.float32)
        best_rec = torch.zeros((b, t), device=ids.device, dtype=torch.float32)

        for idx_k, rk in enumerate(raw_list):
            wk = rk * torch.exp(-decays[idx_k] * dist_norm)[None, :, :]
            wk_sel = torch.where(wk > 0.0, wk, wk.new_full((), -1.0))
            _, top_j = wk_sel.topk(k_sel, dim=-1)
            top_w = wk.gather(-1, top_j)
            valid_k = top_w > 0.0
            safe_j = torch.where(valid_k, top_j, torch.zeros_like(top_j))
            raw_tok = cont_toks.gather(1, safe_j.reshape(b, -1)).view(b, t, k_sel)
            top_tok = torch.where(valid_k, raw_tok, torch.zeros_like(raw_tok))

            same = (top_tok.unsqueeze(-1) == top_tok.unsqueeze(-2)) & valid_k.unsqueeze(-1) & valid_k.unsqueeze(-2)
            same_f = same.float()
            tok_mass = (same_f * top_w.unsqueeze(-2)).sum(dim=-1)
            dk = discounts[idx_k]
            scale_u = (tok_mass - dk).clamp_min(0.05 * tok_mass) / tok_mass.clamp_min(1e-12)
            w_disc = torch.where(valid_k, top_w * scale_u, torch.zeros_like(top_w))
            denom = w_disc.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wn = torch.where(denom > 0.0, w_disc / denom.clamp_min(1e-12), torch.zeros_like(w_disc))

            norm_list.append(wn)
            tok_list.append(top_tok)
            has_list.append(has_k)

            if idx_k < 3:
                tok_cnt = same_f.sum(dim=-1).clamp_min(1.0)
                u_k = (valid_k.float() / tok_cnt).sum(dim=-1)
                c_k = valid_k.float().sum(dim=-1).clamp_min(1.0)
                div_k = torch.where(has_k, u_k / c_k, torch.zeros_like(u_k))
                p_tok = (same_f * wn.unsqueeze(-2)).sum(dim=-1)
                h_k = -(wn * p_tok.clamp_min(1e-12).log()).sum(dim=-1) / math.log(16.0)
                h_k = torch.where(has_k, h_k.clamp(0.0, 2.0), torch.zeros_like(h_k))
                div_stats.append(div_k)
                ent_stats.append(h_k)
                if idx_k == 0:
                    conc1 = (wn * p_tok).sum(dim=-1)
                    top_dist = dist_m.unsqueeze(0).expand(b, t, t).gather(-1, safe_j)
                    best_rec = (wn * torch.exp(-top_dist / 64.0)).sum(dim=-1)
                elif idx_k == 1:
                    conc2 = (wn * p_tok).sum(dim=-1)

        suf_w = torch.stack(norm_list, dim=1)
        suf_toks = torch.stack(tok_list, dim=1)
        has_suf = torch.stack(has_list, dim=-1)

        max_ord = (
            m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float()
            + m4.any(-1).float() + m5.any(-1).float() + m8.any(-1).float()
            + m12.any(-1).float() + m16.any(-1).float()
        ) / 8.0
        c1 = torch.log1p(m1.sum(dim=-1).float()) / 5.0
        c2 = torch.log1p(m2.sum(dim=-1).float()) / 4.0
        c3 = torch.log1p(m3.sum(dim=-1).float()) / 3.0
        c4 = torch.log1p(m4.sum(dim=-1).float()) / 2.5
        v5_feats = torch.stack(
            (max_ord, c1, c2, c3, c4, conc1, conc2, best_rec, *div_stats, *ent_stats), dim=-1
        )
        return suf_w, suf_toks, has_suf, v5_feats, (m1, m2, m3)

    def _pointer_mix(
        self,
        h_final: torch.Tensor,
        h_mid: torch.Tensor,
        ids: torch.Tensor,
        doc_id: torch.Tensor,
        allowed_ptr: torch.Tensor,
        strict_prev: torch.Tensor,
        has_suf: torch.Tensor,
        v5_feats: torch.Tensor,
        m1_p: torch.Tensor,
        m2_p: torch.Tensor,
        m3_p: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        c = self.cfg
        b, t = ids.shape
        assert self._dist_buckets is not None and self._router_bias_init is not None
        has_ptr_src = allowed_ptr.any(dim=-1)
        has_ind_src = strict_prev.any(dim=-1)

        if self.ph > 0 and self.ptr_proj is not None:
            pq, pbefore, pcurr = self.ptr_proj(h_final).view(b, t, 3, self.ph, self.pd).unbind(2)
            pq = pq.transpose(1, 2)
            pbefore = pbefore.transpose(1, 2)
            pcurr = pcurr.transpose(1, 2)
            if t > 1:
                same_prev1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)
                bef_shift = F.pad(pbefore[:, :, :-1, :], (0, 0, 1, 0)) * same_prev1[:, None, :, None].to(pbefore.dtype)
            else:
                same_prev1 = torch.zeros((b, t), dtype=torch.bool, device=ids.device)
                bef_shift = torch.zeros_like(pbefore)
            pkey = pcurr + bef_shift

            if self.ptr_mid_proj is not None:
                if self.ph >= 4:
                    qm2, km2, km3 = self.ptr_mid_proj(h_mid).chunk(3, dim=-1)
                    pq = pq.clone()
                    pkey = pkey.clone()
                    pq[:, 2] = pq[:, 2] + qm2
                    if t > 1:
                        pkey[:, 2] = pkey[:, 2] + F.pad(km2[:, :-1, :], (0, 0, 1, 0)) * same_prev1[:, :, None].to(km2.dtype)
                    # Cabeza 3 (inducción j+1): clave en posición j directamente (sin shift), emparejando h_mid[j] con Q_final[t]
                    pkey[:, 3] = km3
                elif self.ph >= 2:
                    qm, km = self.ptr_mid_proj(h_mid).chunk(2, dim=-1)
                    pq = pq.clone()
                    pkey = pkey.clone()
                    pq[:, 1] = pq[:, 1] + qm
                    if t > 1:
                        pkey[:, 1] = pkey[:, 1] + F.pad(km[:, :-1, :], (0, 0, 1, 0)) * same_prev1[:, :, None].to(km.dtype)

            pq_n = rms_norm(pq, self.eps).float()
            pk_n = rms_norm(pkey, self.eps).float()
            temps = (c.pointer_scale / math.sqrt(self.pd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
            sc = torch.matmul(pq_n, pk_n.transpose(-1, -2)) * temps[None, :, None, None]
            sc = sc + self.ptr_dist_bias[:, self._dist_buckets[:t, :t]].float().unsqueeze(0)

            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed_ptr
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
            sc = sc + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

            if t > 1:
                m1_s = F.pad(m1_p[:, :, :-1], (1, 0), value=False) & allowed_ptr
                m2_s = F.pad(m2_p[:, :, :-1], (1, 0), value=False) & allowed_ptr
                m3_s = F.pad(m3_p[:, :, :-1], (1, 0), value=False) & allowed_ptr
                lb = self.ptr_lex_bias.float()
                if self.use_ind_head:
                    # Cabezas 0..2 usan sufijos desplazados j-1; cabeza 3 (inducción) usa m1_p/m2_p/m3_p directo en j!
                    m1_h = torch.stack((m1_s, m1_s, m1_s, m1_p), dim=1).float()
                    m2_h = torch.stack((m2_s, m2_s, m2_s, m2_p), dim=1).float()
                    m3_h = torch.stack((m3_s, m3_s, m3_s, m3_p), dim=1).float()
                    sc = (
                        sc
                        + lb[:, 0][None, :, None, None] * m1_h
                        + lb[:, 1][None, :, None, None] * m2_h
                        + lb[:, 2][None, :, None, None] * m3_h
                    )
                else:
                    sc = (
                        sc
                        + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
                        + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
                        + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
                    )

            if self.use_ind_head:
                head_allowed = torch.stack(
                    (allowed_ptr, allowed_ptr, allowed_ptr, strict_prev), dim=1
                )
            else:
                head_allowed = allowed_ptr.unsqueeze(1).expand(b, self.ph, t, t)

            sc = sc.masked_fill(~head_allowed, -1e9)
            if c.pointer_null_key:
                null_col = torch.zeros((b, self.ph, t, 1), device=sc.device, dtype=torch.float32)
                full_h = F.softmax(torch.cat((sc, null_col), dim=-1), dim=-1)
                copy_h = full_h[..., :-1] * head_allowed.float()
                null_h = full_h[..., -1]
            else:
                copy_h = F.softmax(sc, dim=-1) * head_allowed.float()
                null_h = None
        else:
            copy_h = None
            null_h = None

        r_logits = self.out_gate(h_final).float() + self._router_bias_init.float()
        r_logits = r_logits + self.suf_stat_gate(v5_feats.to(self.suf_stat_gate.weight.dtype)).float()

        gen_mask = torch.zeros((b, t, 1), device=ids.device, dtype=torch.bool)
        if self.ph > 0:
            if self.use_ind_head:
                ptr_mask = torch.stack(
                    (~has_ptr_src, ~has_ptr_src, ~has_ptr_src, ~has_ind_src), dim=-1
                )
            else:
                ptr_mask = (~has_ptr_src).unsqueeze(-1).expand(b, t, self.ph)
            branch_mask = torch.cat((gen_mask, ptr_mask, ~has_suf), dim=-1)
        else:
            branch_mask = torch.cat((gen_mask, ~has_suf), dim=-1)

        r_logits = r_logits.masked_fill(branch_mask, -1e9)
        mix_probs = F.softmax(r_logits, dim=-1)
        return copy_h, mix_probs, null_h

    def _compute_logits(
        self,
        h_final: torch.Tensor,
        ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf3_ids: torch.Tensor,
        suf4_ids: torch.Tensor,
        doc_id: torch.Tensor,
        lex_drop_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.head(h_final).float()
        if self.engram_logit_head is not None:
            logits = logits + self.engram_logit_head(
                h_final, ids, canon_ids, suf3_ids, suf4_ids, doc_id, lex_drop_p=lex_drop_p
            )
        if self.calib_a is not None and self.calib_b is not None:
            logits = logits + F.logsigmoid(self.calib_a.float() * logits + self.calib_b.float())
        return logits

    def _compute_loss(
        self,
        h_final: torch.Tensor,
        copy_h: torch.Tensor | None,
        mix_probs: torch.Tensor,
        null_h: torch.Tensor | None,
        suf_w: torch.Tensor,
        suf_toks: torch.Tensor,
        cont_toks: torch.Tensor,
        ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf3_ids: torch.Tensor,
        suf4_ids: torch.Tensor,
        doc_id: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None,
        global_rw_norm: bool,
        balance: torch.Tensor,
        z_loss_scale: torch.Tensor | float,
        lex_drop_p: torch.Tensor | None,
    ) -> torch.Tensor:
        logits = self._compute_logits(h_final, ids, canon_ids, suf3_ids, suf4_ids, doc_id, lex_drop_p=lex_drop_p)
        log_z = logits.logsumexp(dim=-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        w_gen = mix_probs[..., 0]
        w_suf = mix_probs[..., 1 + self.ph :]
        p_cpy = torch.zeros_like(w_gen)

        if self.ph > 0 and copy_h is not None:
            w_ptr = mix_probs[..., 1 : 1 + self.ph]
            if null_h is not None:
                w_gen = w_gen + (w_ptr * null_h.transpose(1, 2)).sum(dim=-1)
            id_eq = (ids[:, None, :] == y[:, :, None]).float()
            if self.use_ind_head:
                w_dir = w_ptr[..., :3].transpose(1, 2).unsqueeze(-1)
                p_cpy = p_cpy + (w_dir * copy_h[:, :3] * id_eq.unsqueeze(1)).sum(dim=(1, 3))
                ind_eq = (cont_toks[:, None, :] == y[:, :, None]).float()
                p_cpy = p_cpy + (w_ptr[..., 3].unsqueeze(-1) * copy_h[:, 3] * ind_eq).sum(dim=-1)
            else:
                p_cpy = p_cpy + (w_ptr.transpose(1, 2).unsqueeze(-1) * copy_h * id_eq.unsqueeze(1)).sum(dim=(1, 3))

        cont_eq = (suf_toks == y[:, None, :, None]).float()
        p_cpy = p_cpy + (w_suf.transpose(1, 2).unsqueeze(-1) * suf_w * cont_eq).sum(dim=(1, 3))

        tok_nll = -torch.logaddexp(
            w_gen.clamp_min(1e-30).log() - ce,
            p_cpy.clamp_min(1e-30).log(),
        )

        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if self.cfg.num_experts > 0 and self.cfg.moe_aux_weight > 0.0:
            loss = loss + self.cfg.moe_aux_weight * balance
        if self.cfg.z_loss_weight > 0.0:
            loss = loss + (self.cfg.z_loss_weight * z_loss_scale) * log_z.square().mean()
        return loss

    def _backbone(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        router_row_weights: torch.Tensor | None = None,
        lex_drop_p: torch.Tensor | None = None,
        resid_drop_p: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        c = self.cfg
        b, t = ids.shape
        self._ensure_buffers(t, ids.device)
        assert self._tri is not None and self._cos is not None and self._sin is not None
        eos = c.eos_token_id
        doc_id = doc_ids_from_eos(ids, eos)
        not_eos = ids.ne(eos)

        allowed = (doc_id[:, :, None] == doc_id[:, None, :]) & self._tri[:t, :t]
        if attention_mask is not None and not torch.all(attention_mask == 1):
            pad_keep = attention_mask[:, :t].bool()
            allowed_sdpa = allowed & pad_keep[:, None, :]
            all_false = ~allowed_sdpa.any(dim=-1, keepdim=True)
            allowed_sdpa = allowed_sdpa | (all_false & self._tri[:t, :t].unsqueeze(0))
            allowed_ptr = allowed & pad_keep[:, None, :] & not_eos[:, None, :]
        else:
            pad_keep = None
            allowed_sdpa = allowed
            allowed_ptr = allowed & not_eos[:, None, :]

        precomp = self._causal_suffix_masks(ids, allowed_ptr)

        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = rms_norm(x, self.eps)

        if t > 1:
            prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.lag.to(x.dtype) * prev_x * not_eos.unsqueeze(-1).to(x.dtype)
        if self.lag2 is not None and t > 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = not_eos & prev1_id.ne(eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1).to(x.dtype)

        canon_ids = self.canon_map[ids]
        suf3_ids = self.suf3_map[ids]
        pre3_ids = self.pre3_map[ids]
        suf4_ids = self.suf4_map[ids]

        # MorphEmbed neuronal en capa 0
        if self.morph_proj is not None and self.morph_gate is not None and self.morph_suf3 is not None:
            m_cat = torch.cat(
                (
                    self.morph_suf3(suf3_ids).to(x.dtype),
                    self.morph_pre3(pre3_ids).to(x.dtype),
                    self.morph_suf4(suf4_ids).to(x.dtype),
                ),
                dim=-1,
            )
            m_cat = tensor_dropout(rms_norm(m_cat, self.eps), lex_drop_p, self.training)
            m_vec = rms_norm(self.morph_proj(m_cat), self.eps)
            x = x + m_vec * torch.sigmoid(self.morph_gate(x) - 1.5) * not_eos.unsqueeze(-1).to(x.dtype)

        if c.lex_v6_tables > 0 and self.lex_v6_proj is not None and self.lex_v6_gates is not None:
            ids64 = ids.to(torch.int64)
            cid64 = canon_ids.to(torch.int64)
            s3 = suf3_ids.to(torch.int64)
            p3 = pre3_ids.to(torch.int64)
            s4 = suf4_ids.to(torch.int64)

            same1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False) & not_eos if t > 1 else torch.zeros_like(not_eos)
            same2 = same1 & F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False) if t > 2 else torch.zeros_like(not_eos)
            same3 = same2 & F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False) if t > 3 else torch.zeros_like(not_eos)
            same4 = same3 & F.pad(doc_id[:, 4:] == doc_id[:, :-4], (4, 0), value=False) if t > 4 else torch.zeros_like(not_eos)

            prev1 = F.pad(ids64[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(ids64, eos)
            prev2 = F.pad(ids64[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(ids64, eos)
            c1 = F.pad(cid64[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(cid64, eos)
            c2 = F.pad(cid64[:, :-2], (2, 0), value=eos).masked_fill(~same2, eos) if t > 2 else torch.full_like(cid64, eos)
            c3 = F.pad(cid64[:, :-3], (3, 0), value=eos).masked_fill(~same3, eos) if t > 3 else torch.full_like(cid64, eos)
            c4 = F.pad(cid64[:, :-4], (4, 0), value=eos).masked_fill(~same4, eos) if t > 4 else torch.full_like(cid64, eos)
            s3_p1 = F.pad(s3[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s3, eos)
            s4_p1 = F.pad(s4[:, :-1], (1, 0), value=eos).masked_fill(~same1, eos) if t > 1 else torch.full_like(s4, eos)

            raw_hashes = (
                (prev1 * 40503 + ids64),
                (prev2 * 68917 + prev1 * 31337 + ids64),
                (c1 * 32771 + cid64),
                (c2 * 68917 + c1 * 31337 + cid64),
                (c3 * 131071 + c2 * 68917 + c1 * 31337 + cid64),
                (c4 * 19349663 + c3 * 131071 + c2 * 68917 + c1 * 31337 + cid64),
                (c2 * 73856093 + cid64 * 19349663 + 997),
                (s3_p1 * 49979687 + s3 * 92821 + 17),
                (s3_p1 * 83492791 + p3 * 15485863 + s3 * 1000003),
                (s4_p1 * 32452843 + s4 * 64513 + 31337),
            )
            g_lex = torch.sigmoid(self.lex_v6_gates(x) - 1.5).to(x.dtype)
            parts = [
                rms_norm(tbl(h_idx % mod).to(x.dtype), self.eps) * g_lex[..., k : k + 1]
                for k, (tbl, mod, h_idx) in enumerate(zip(self.lex_v6_embs, self.lex_v6_mods, raw_hashes))
            ]
            lex_cat = tensor_dropout(torch.cat(parts, dim=-1), lex_drop_p, self.training)
            x = x + self.lex_v6_proj(lex_cat)

        if c.rosa_layer0 and self.rosa_scale is not None and self.rosa_gate is not None:
            x = self._rosa0_inject(ids, x, precomp)

        cos = self._cos[:, :, :t].to(x.dtype)
        sin = self._sin[:, :, :t].to(x.dtype)
        sdpa_mask = allowed_sdpa.unsqueeze(1) if (c.intra_doc_mask or pad_keep is not None) else None

        # Expansión inicial a N streams mHC, o banco Block-AttnRes, o residual estándar 3D
        x_s = x.unsqueeze(-2).expand(b, t, c.mhc_streams, self.d).clone() if c.mhc_streams > 1 else x
        ar_blocks: list[torch.Tensor] | None = [x] if self.attnres_blk > 0 else None
        ar_partial: torch.Tensor | None = None

        v0: torch.Tensor | None = None
        h_mid = x
        mid_idx = min(c.pointer_mid_layer, self.n_eff_layers - 1)
        readout_acc: torch.Tensor | None = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0

        for idx_l, blk in enumerate(self.layers):
            if ar_blocks is not None and self.attnres_q is not None:
                # Moonshot Block-AttnRes: mezcla softmax dependiente del token sobre bloques previos + suma parcial actual
                if ar_partial is None and len(ar_blocks) == 1:
                    x_s = ar_blocks[0]
                else:
                    src_list = ar_blocks if ar_partial is None else (ar_blocks + [ar_partial])
                    v_stack = torch.stack(src_list, dim=0)
                    k_norm = rms_norm(v_stack, self.eps).float()
                    q_l = self.attnres_q[idx_l].float()
                    sc_d = torch.einsum("d,kbtd->kbt", q_l, k_norm)
                    a_d = F.softmax(sc_d, dim=0).to(x.dtype)
                    x_s = (a_d.unsqueeze(-1) * v_stack).sum(dim=0)

            x_in_layer = x_s
            if idx_l in self.engram_layer_set:
                if c.mhc_streams > 1:
                    h_cur = x_s.mean(dim=-2)
                    h_eg = self.engrams[str(idx_l)](h_cur, canon_ids, ids, doc_id, lex_drop_p=lex_drop_p)
                    x_s = x_s + (h_eg - h_cur).unsqueeze(-2)
                else:
                    x_s = self.engrams[str(idx_l)](x_s, canon_ids, ids, doc_id, lex_drop_p=lex_drop_p)

            if idx_l == self.rosa_mid_idx and self.rosa2_scale is not None and self.rosa2_gate is not None:
                if c.mhc_streams > 1:
                    h_cur = x_s.mean(dim=-2)
                    h_r2 = self._rosa2_inject(h_cur, canon_ids, precomp)
                    x_s = x_s + (h_r2 - h_cur).unsqueeze(-2)
                else:
                    x_s = self._rosa2_inject(x_s, canon_ids, precomp)

            x_s, v0, bl = blk(
                x_s, cos, sin, doc_id, ids, v0=v0, attn_mask=sdpa_mask, pad_keep=pad_keep,
                router_row_weights=router_row_weights, lex_drop_p=lex_drop_p, resid_drop_p=resid_drop_p,
            )
            if ar_blocks is not None:
                delta_l = x_s - x_in_layer
                ar_partial = delta_l if ar_partial is None else (ar_partial + delta_l)
                if ((idx_l + 1) % self.attnres_blk) == 0:
                    ar_blocks.append(ar_partial)
                    ar_partial = None

            h_layer = x_s.mean(dim=-2) if c.mhc_streams > 1 else x_s
            if idx_l == mid_idx:
                h_mid = rms_norm(h_layer, self.eps)
            if self.readout_weights is not None:
                contrib = self.readout_weights[idx_l].to(h_layer.dtype) * rms_norm(h_layer, self.eps)
                readout_acc = contrib if readout_acc is None else (readout_acc + contrib)
            if blk.is_moe:
                balance = balance + bl
                n_moe += 1

        if ar_blocks is not None and self.attnres_q is not None:
            src_list = ar_blocks if ar_partial is None else (ar_blocks + [ar_partial])
            v_stack = torch.stack(src_list, dim=0)
            k_norm = rms_norm(v_stack, self.eps).float()
            q_out = self.attnres_q[self.n_eff_layers].float()
            sc_out = torch.einsum("d,kbtd->kbt", q_out, k_norm)
            a_out = F.softmax(sc_out, dim=0).to(x.dtype)
            x_out = (a_out.unsqueeze(-1) * v_stack).sum(dim=0)
        elif self.mhc_out_weights is not None and c.mhc_streams > 1:
            ow = F.softmax(self.mhc_out_weights.float(), dim=-1).to(x_s.dtype)
            x_out = (ow.view(1, 1, c.mhc_streams, 1) * x_s).sum(dim=-2)
        else:
            x_out = x_s

        if readout_acc is not None:
            x_out = x_out + readout_acc
        if self.post_engram is not None:
            x_out = self.post_engram(x_out, canon_ids, ids, doc_id, lex_drop_p=lex_drop_p)

        h_final = rms_norm(x_out, self.eps)
        return (
            h_final, h_mid, doc_id, canon_ids, suf3_ids, suf4_ids,
            allowed_ptr, precomp, balance / max(1, n_moe),
        )

    def distributions(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        aux: bool = False,
        router_row_weights: torch.Tensor | None = None,
        lex_drop_p: torch.Tensor | None = None,
        resid_drop_p: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        (
            h_final, h_mid, doc_id, canon_ids, suf3_ids, suf4_ids,
            allowed_ptr, precomp, bal_avg,
        ) = self._backbone(
            ids,
            attention_mask=attention_mask,
            router_row_weights=router_row_weights,
            lex_drop_p=lex_drop_p,
            resid_drop_p=resid_drop_p,
        )
        logits = self._compute_logits(h_final, ids, canon_ids, suf3_ids, suf4_ids, doc_id, lex_drop_p=lex_drop_p)
        suf_w, suf_toks, has_suf, v5_feats, (m1_p, m2_p, m3_p) = self._suffix_branches(ids, canon_ids, precomp)
        strict_prev = precomp[3]
        cont_toks = precomp[-1]
        copy_h, mix_probs, null_h = self._pointer_mix(
            h_final, h_mid, ids, doc_id, allowed_ptr, strict_prev, has_suf, v5_feats, m1_p, m2_p, m3_p
        )
        if aux:
            return logits, copy_h, mix_probs, null_h, suf_w, suf_toks, cont_toks, bal_avg
        return logits, copy_h, mix_probs, null_h, suf_w, suf_toks, cont_toks

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        router_row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = False,
        z_loss_scale: torch.Tensor | float = 1.0,
        lex_drop_p: torch.Tensor | None = None,
        resid_drop_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            h_final, h_mid, doc_id, canon_ids, suf3_ids, suf4_ids,
            allowed_ptr, precomp, bal_avg,
        ) = self._backbone(
            ids,
            attention_mask=None,
            router_row_weights=router_row_weights,
            lex_drop_p=lex_drop_p,
            resid_drop_p=resid_drop_p,
        )
        suf_w, suf_toks, has_suf, v5_feats, (m1_p, m2_p, m3_p) = self._suffix_branches(ids, canon_ids, precomp)
        strict_prev = precomp[3]
        cont_toks = precomp[-1]
        copy_h, mix_probs, null_h = self._pointer_mix(
            h_final, h_mid, ids, doc_id, allowed_ptr, strict_prev, has_suf, v5_feats, m1_p, m2_p, m3_p
        )
        return self._compute_loss(
            h_final, copy_h, mix_probs, null_h, suf_w, suf_toks, cont_toks,
            ids, canon_ids, suf3_ids, suf4_ids, doc_id, y,
            row_weights, global_rw_norm, bal_avg, z_loss_scale, lex_drop_p,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutput:
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        b, t = input_ids.shape
        logits, copy_h, mix_probs, null_h, suf_w, suf_toks, cont_toks = self.distributions(
            input_ids, attention_mask=attention_mask, aux=False
        )
        w_gen = mix_probs[..., 0:1]
        w_suf = mix_probs[..., 1 + self.ph :]
        gen_p = F.softmax(logits, dim=-1)
        probs = w_gen * gen_p

        if self.ph > 0 and copy_h is not None:
            w_ptr = mix_probs[..., 1 : 1 + self.ph]
            if null_h is not None:
                probs = probs + (w_ptr * null_h.transpose(1, 2)).sum(dim=-1, keepdim=True) * gen_p
            if self.use_ind_head:
                cpy_dir = (w_ptr[..., :3].transpose(1, 2).unsqueeze(-1) * copy_h[:, :3]).sum(dim=1)
                cpy_ind = w_ptr[..., 3].unsqueeze(-1) * copy_h[:, 3]
                probs.scatter_add_(-1, input_ids.unsqueeze(1).expand_as(cpy_dir), cpy_dir)
                probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand_as(cpy_ind), cpy_ind)
            else:
                cpy_total = (w_ptr.transpose(1, 2).unsqueeze(-1) * copy_h).sum(dim=1)
                probs.scatter_add_(-1, input_ids.unsqueeze(1).expand_as(cpy_total), cpy_total)

        suf_probs = (w_suf.transpose(1, 2).unsqueeze(-1) * suf_w).permute(0, 2, 1, 3).reshape(b, t, -1)
        suf_idx = suf_toks.permute(0, 2, 1, 3).reshape(b, t, -1)
        probs.scatter_add_(-1, suf_idx, suf_probs)
        logp = probs.clamp_min(1e-30).log()

        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=logp)


Sub1V11ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
