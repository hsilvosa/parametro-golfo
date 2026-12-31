"""Optimizador NorMuon V4 + Safe Dense AdEMAMix + AdamW regularizado en tablas dispersas (wd=0.03) + Dual Post-hoc EMA."""

from __future__ import annotations

import math
import torch
from torch import nn


class DualWeightEMA:
    """Post-hoc EMA multi-escala (EDM2): mantiene dos sombras (lenta y rápida) vectorizadas con foreach sin FLOPs extra."""

    def __init__(self, model: nn.Module, slow_alpha: float = 0.0015, fast_alpha: float = 0.0030) -> None:
        self.slow_alpha = float(slow_alpha)
        self.fast_alpha = float(fast_alpha)
        self.slow: dict[str, torch.Tensor] = {}
        self.fast: dict[str, torch.Tensor] = {}
        self._fp32_params: list[torch.Tensor] = []
        self._fp32_slow: list[torch.Tensor] = []
        self._fp32_fast: list[torch.Tensor] = []
        self._other_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []

        for k, v in list(model.named_parameters()) + list(model.named_buffers()):
            ck = k.replace("._orig_mod.", ".")
            if v.is_floating_point():
                s_buf = v.detach().clone().float()
                f_buf = v.detach().clone().float()
                self.slow[ck] = s_buf
                self.fast[ck] = f_buf
                if v.dtype == torch.float32:
                    self._fp32_params.append(v.detach())
                    self._fp32_slow.append(s_buf)
                    self._fp32_fast.append(f_buf)
                else:
                    self._other_items.append((v.detach(), s_buf, f_buf, True))
            else:
                s_buf = v.detach().clone()
                f_buf = v.detach().clone()
                self.slow[ck] = s_buf
                self.fast[ck] = f_buf
                self._other_items.append((v.detach(), s_buf, f_buf, False))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        del model
        a_slow = max(1.0 / max(step, 1), self.slow_alpha)
        a_fast = max(1.0 / max(step, 1), self.fast_alpha)
        if self._fp32_params:
            torch._foreach_lerp_(self._fp32_slow, self._fp32_params, a_slow)
            torch._foreach_lerp_(self._fp32_fast, self._fp32_params, a_fast)
        for src, s_buf, f_buf, is_fp in self._other_items:
            if is_fp:
                vf = src.float()
                s_buf.lerp_(vf, a_slow)
                f_buf.lerp_(vf, a_fast)
            else:
                s_buf.copy_(src)
                f_buf.copy_(src)

    def export_state_dict(self, model: nn.Module, which: str = "slow") -> dict[str, torch.Tensor]:
        src = self.slow if which == "slow" else self.fast
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            out[ck] = src[ck].detach().cpu().to(v.dtype)
        return out

    def state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "slow": {k: v.detach().cpu() for k, v in self.slow.items()},
            "fast": {k: v.detach().cpu() for k, v in self.fast.items()},
        }

    def load_state_dict(self, sd: dict[str, dict[str, torch.Tensor]]) -> None:
        for name, dst in (("slow", self.slow), ("fast", self.fast)):
            for k, v in sd[name].items():
                if k in dst:
                    dst[k].copy_(v.to(dst[k].device, dtype=dst[k].dtype))
                else:
                    dst[k] = v.clone()


class AdEMAMixOptimizer:
    """Safe Dense-Only AdEMAMix sobre matrices densas 2D no-Muon y proyecciones."""

    def __init__(
        self,
        param_groups: list[dict[str, object]],
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta3: float = 0.995,
        alpha: float = 3.0,
        t_alpha_beta3: int = 1500,
        eps: float = 1e-8,
    ) -> None:
        self.param_groups = param_groups
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.beta3 = float(beta3)
        self.alpha = float(alpha)
        self.t_alpha_beta3 = max(1, int(t_alpha_beta3))
        self.eps = float(eps)
        self.step_count = 0
        self.state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for pg in self.param_groups:
            for p in pg["params"]:  # type: ignore[union-attr]
                self.state[id(p)] = (
                    torch.zeros_like(p, dtype=torch.float32),
                    torch.zeros_like(p, dtype=torch.float32),
                    torch.zeros_like(p, dtype=torch.float32),
                )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:  # type: ignore[union-attr]
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def _alpha_beta3(self, step: int) -> tuple[float, float]:
        if self.alpha <= 0.0:
            return 0.0, self.beta1
        frac = min(1.0, float(step) / float(self.t_alpha_beta3))
        a_t = self.alpha * frac
        la = math.log(max(1.0 - self.beta1, 1e-12))
        lb = math.log(max(1.0 - self.beta3, 1e-12))
        b3_t = 1.0 - math.exp((1.0 - frac) * la + frac * lb)
        return a_t, b3_t

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        t = self.step_count
        b1, b2 = self.beta1, self.beta2
        a_t, b3_t = self._alpha_beta3(t)
        inv_bc1 = 1.0 / (1.0 - b1**t)
        inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - b2**t)

        for pg in self.param_groups:
            lr = float(pg["lr"])  # type: ignore[arg-type]
            wd = float(pg["weight_decay"])  # type: ignore[arg-type]
            for p in pg["params"]:  # type: ignore[union-attr]
                if p.grad is None:
                    continue
                g = p.grad.float()
                m1, m2, v = self.state[id(p)]
                m1.mul_(b1).add_(g, alpha=1.0 - b1)
                m2.mul_(b3_t).add_(g, alpha=1.0 - b3_t)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                upd = m1.mul(inv_bc1).add_(m2, alpha=a_t).div_(denom)
                p.add_(upd.to(p.dtype), alpha=-lr)

    def state_dict(self) -> dict[str, object]:
        tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for pg in self.param_groups:
            for p in pg["params"]:  # type: ignore[union-attr]
                m1, m2, v = self.state[id(p)]
                tensors.append((m1.cpu(), m2.cpu(), v.cpu()))
        return {"step_count": self.step_count, "tensors": tensors}

    def load_state_dict(self, sd: dict[str, object]) -> None:
        self.step_count = int(sd["step_count"])  # type: ignore[arg-type]
        tensors = sd["tensors"]  # type: ignore[assignment]
        idx = 0
        for pg in self.param_groups:
            for p in pg["params"]:  # type: ignore[union-attr]
                m1, m2, v = self.state[id(p)]
                s1, s2, sv = tensors[idx]  # type: ignore[index]
                m1.copy_(s1.to(m1.device, dtype=m1.dtype))
                m2.copy_(s2.to(m2.device, dtype=m2.dtype))
                v.copy_(sv.to(v.device, dtype=v.dtype))
                idx += 1


class NorMuonV4V11Optimizer:
    """NorMuon V4 (2D NS5 + MoE 3D NS3, Cautious WD) + Safe Dense AdEMAMix + AdamW (wd=0.03 tablas hash, wd=0 escalares)."""

    def __init__(
        self,
        model: nn.Module,
        batch: int = 100,
        muon_lr: float = 0.017,
        emb_lr: float = 0.008,
        pairs_lr: float = 0.007,
        head_lr: float = 0.0018,
        scalar_lr: float = 0.007,
        router_lr: float = 0.0025,
        muon_wd: float = 0.025,
        emb_wd: float = 0.0,
        pairs_wd: float = 0.03,
        head_wd: float = 0.1,
        normuon_beta2: float = 0.95,
        normuon_power: float = 0.25,
        cautious_wd: bool = True,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
        ademamix_t_warmup: int = 1500,
        warmup_steps: int = 30,
        momentum_ramp: int = 400,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        lr_floor: float = 0.005,
        ns_trunk: int = 5,
        ns_experts: int = 3,
    ) -> None:
        self.muon_lr = float(muon_lr)
        self.muon_wd = float(muon_wd)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_power = float(normuon_power)
        self.cautious_wd = bool(cautious_wd)
        self.warmup_steps = int(warmup_steps)
        self.momentum_ramp = int(momentum_ramp)
        self.decay_frac = float(decay_frac)
        self.decay_shape = str(decay_shape)
        self.lr_floor = float(lr_floor)
        self.ns_trunk = int(ns_trunk)
        self.ns_experts = int(ns_experts)

        self.groups_2d: dict[tuple[int, int, int], list[nn.Parameter]] = {}
        self.params_3d: list[tuple[nn.Parameter, int]] = []
        adam_buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        dense_ademamix_buckets: dict[tuple[float, float], list[nn.Parameter]] = {}

        seen: set[int] = set()
        for raw_name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            name = raw_name.replace("._orig_mod.", ".")

            is_moe_3d = p.ndim == 3 and (name.endswith(".w_up") or name.endswith(".w_down"))
            is_backbone_2d = (
                p.ndim == 2
                and min(p.shape) >= 8
                and name.startswith("layers.")
                and not any(
                    x in name
                    for x in (
                        "router",
                        "gate_proj",
                        "mhc_",
                        "ple_emb",
                        "ple_proj",
                        "ple_gate",
                        "canon_",
                        ".act.coeff",
                        "expert_act.coeff",
                    )
                )
            )

            if is_moe_3d:
                rdim = -1 if name.endswith(".w_up") else -2
                self.params_3d.append((p, rdim))
            elif is_backbone_2d:
                rdim = -2 if name.endswith(".up.weight") else -1
                self.groups_2d.setdefault((p.shape[0], p.shape[1], rdim), []).append(p)
            elif name == "tokens.weight":
                adam_buckets.setdefault((emb_lr, emb_wd), []).append(p)
            elif (
                "lex_v6_embs" in name
                or "ple_emb" in name
                or "morph_suf" in name
                or "morph_pre" in name
                or "engram_logit_head.tables" in name
                or any(tok in name for tok in (".t2_", ".t3_", ".t4_", ".ts_", ".tr2", ".tr3"))
            ):
                # Regularización anti-sobreajuste multi-época en tablas dispersas (wd=0.03)
                adam_buckets.setdefault((pairs_lr, pairs_wd), []).append(p)
            elif (
                p.ndim != 2
                or min(p.shape) < 8
                or "canon_" in name
                or "dw_weight" in name
                or ".coeff" in name
                or "attnres_q" in name
                or name
                in (
                    "ptr_dist_bias",
                    "ptr_lex_bias",
                    "suf_stat_gate.weight",
                    "rosa_gate.weight",
                    "rosa2_gate.weight",
                    "morph_gate.weight",
                )
            ):
                # Escalares, splines, convs, biases mHC -> AdamW limpio wd=0 (nunca AdEMAMix en 1D/puertas)
                adam_buckets.setdefault((scalar_lr, 0.0), []).append(p)
            elif "router" in name:
                adam_buckets.setdefault((router_lr, 0.0), []).append(p)
            else:
                # Safe Dense-Only AdEMAMix estrictamente en matrices densas 2D no-Muon (head, u_vocab, proyecciones, mHC proj)
                wd = 0.0 if any(x in name for x in ("gate", "out_gate", "lex_v6_gates", "ple_gate", "mhc_")) else head_wd
                dense_ademamix_buckets.setdefault((head_lr, wd), []).append(p)

        use_cuda = next(model.parameters()).is_cuda
        sparse_beta2 = 0.96 ** (batch / 100.0)
        self.adam = torch.optim.AdamW(
            [
                {"params": ps, "lr": lr, "peak": lr, "weight_decay": wd}
                for (lr, wd), ps in adam_buckets.items()
            ],
            betas=(0.9, sparse_beta2),
            fused=use_cuda,
        )
        self.dense_ademamix = AdEMAMixOptimizer(
            [
                {"params": ps, "lr": lr, "peak": lr, "weight_decay": wd}
                for (lr, wd), ps in dense_ademamix_buckets.items()
            ],
            beta1=0.9,
            beta2=0.999,
            beta3=ademamix_beta3,
            alpha=ademamix_alpha,
            t_alpha_beta3=ademamix_t_warmup,
        )

        self.buffers_2d = [
            ps[0].new_zeros(len(ps), m, n)
            for (m, n, _), ps in self.groups_2d.items()
        ]
        self.v_2d = [
            ps[0].new_zeros(len(ps), 1 if rdim == -2 else m, 1 if rdim == -1 else n, dtype=torch.float32)
            for (m, n, rdim), ps in self.groups_2d.items()
        ]
        self.buffers_3d = [torch.zeros_like(p) for p, _ in self.params_3d]
        self.v_3d = [
            p.new_zeros(
                p.shape[0],
                1 if rdim == -2 else p.shape[1],
                1 if rdim == -1 else p.shape[2],
                dtype=torch.float32,
            )
            for p, rdim in self.params_3d
        ]

    def muon_step_flops(self) -> int:
        tot = 0
        for (m, n, _), ps in self.groups_2d.items():
            a, b = min(m, n), max(m, n)
            tot += 2 * self.ns_trunk * len(ps) * (a * a) * (2 * b + a)
        for p, _ in self.params_3d:
            e, m, n = p.shape
            a, b = min(m, n), max(m, n)
            tot += 2 * self.ns_experts * e * (a * a) * (2 * b + a)
        return tot

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        self.dense_ademamix.zero_grad(set_to_none=set_to_none)
        for ps in self.groups_2d.values():
            for p in ps:
                p.grad = None
        for p, _ in self.params_3d:
            p.grad = None

    @staticmethod
    def _ns(grad: torch.Tensor, steps: int) -> torch.Tensor:
        m, n = grad.shape[-2], grad.shape[-1]
        x = grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        transposed = m > n
        if transposed:
            x = x.mT
        for _ in range(steps):
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.baddbmm(x, b, x, beta=3.4445)
        return (x.mT if transposed else x).float()

    def _apply_normuon_v4(self, upd: torch.Tensor, v_buf: torch.Tensor, rdim: int) -> torch.Tensor:
        orig_rms = upd.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        v_buf.lerp_(upd.pow(2).mean(dim=rdim, keepdim=True), 1.0 - self.normuon_beta2)
        scaled = upd * v_buf.clamp_min(1e-10).pow(-self.normuon_power)
        new_rms = scaled.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        return scaled * (orig_rms / (new_rms + 1e-7))

    def schedule_progress(self, step_idx: int, total_steps: int) -> tuple[float, float]:
        warm = min((step_idx + 1) / max(self.warmup_steps, 1), 1.0)
        if step_idx < self.warmup_steps:
            return warm, 0.0
        decay_steps = max(1, int(round(total_steps * self.decay_frac)))
        decay_start = max(self.warmup_steps, total_steps - decay_steps)
        if step_idx < decay_start:
            return 1.0, 0.0
        prog = min(1.0, (step_idx - decay_start) / max(1, total_steps - 1 - decay_start))
        if self.decay_shape == "sqrt":
            rem = 1.0 - math.sqrt(prog)
        elif self.decay_shape == "cosine":
            rem = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            rem = 1.0 - prog
        return self.lr_floor + (1.0 - self.lr_floor) * rem, prog

    @torch.no_grad()
    def step(self, step_idx: int, total_steps: int) -> float:
        scale, _ = self.schedule_progress(step_idx, total_steps)
        for pg in self.adam.param_groups:
            pg["lr"] = pg["peak"] * scale
        self.adam.step()

        for pg in self.dense_ademamix.param_groups:
            pg["lr"] = float(pg["peak"]) * scale  # type: ignore[arg-type]
        self.dense_ademamix.step()

        beta = min(0.95, 0.85 + 0.10 * (step_idx / max(self.momentum_ramp, 1)))
        lr = self.muon_lr * scale

        for buf, v_buf, ((m, n, rdim), ps) in zip(
            self.buffers_2d, self.v_2d, self.groups_2d.items(), strict=True
        ):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1.0 - beta)
            nesterov = grad.lerp(buf, beta)
            upd = self._ns(nesterov, steps=self.ns_trunk)
            upd = self._apply_normuon_v4(upd, v_buf, rdim)
            shape_scale = max(1.0, (m / n) ** 0.5)
            upd_list = upd.unbind(0)
            if self.cautious_wd and self.muon_wd > 0.0:
                for p, u in zip(ps, upd_list, strict=True):
                    mask = (u * p) > 0
                    p.add_(p * mask, alpha=-self.muon_wd * lr)
                    p.add_(u, alpha=-lr * shape_scale)
            else:
                if self.muon_wd > 0.0:
                    torch._foreach_mul_(ps, 1.0 - self.muon_wd * lr)
                torch._foreach_add_(ps, upd_list, alpha=-lr * shape_scale)

        for (p, rdim), buf, v_buf in zip(self.params_3d, self.buffers_3d, self.v_3d, strict=True):
            if p.grad is None:
                continue
            buf.lerp_(p.grad, 1.0 - beta)
            nesterov = p.grad.lerp(buf, beta)
            upd = self._ns(nesterov, steps=self.ns_experts)
            upd = self._apply_normuon_v4(upd, v_buf, rdim)
            shape_scale = max(1.0, (p.shape[2] / p.shape[1]) ** 0.5)
            if self.cautious_wd and self.muon_wd > 0.0:
                mask = (upd * p) > 0
                p.add_(p * mask, alpha=-self.muon_wd * lr)
            elif self.muon_wd > 0.0:
                p.mul_(1.0 - self.muon_wd * lr)
            p.add_(upd, alpha=-lr * shape_scale)

        return lr

    def state_dict(self) -> dict[str, object]:
        return {
            "adam": self.adam.state_dict(),
            "dense_ademamix": self.dense_ademamix.state_dict(),
            "buffers_2d": [b.cpu() for b in self.buffers_2d],
            "v_2d": [v.cpu() for v in self.v_2d],
            "buffers_3d": [b.cpu() for b in self.buffers_3d],
            "v_3d": [v.cpu() for v in self.v_3d],
        }

    def load_state_dict(self, sd: dict[str, object]) -> None:
        self.adam.load_state_dict(sd["adam"])  # type: ignore[arg-type]
        self.dense_ademamix.load_state_dict(sd["dense_ademamix"])  # type: ignore[arg-type]
        for dst, src in zip(self.buffers_2d, sd["buffers_2d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_2d, sd["v_2d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.buffers_3d, sd["buffers_3d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_3d, sd["v_3d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
