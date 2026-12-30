"""Optimizador NorMuon V4 (Split Q/K/V, v^-0.25 col-up/row-down, NS5 tronco / NS3 expertos MoE) + Cautious WD + WSD 1-sqrt + EMA."""

from __future__ import annotations

import math
import torch
from torch import nn

NS_TRUNK = 5


class WeightEMA:
    """Promedio móvil exponencial de pesos (`alpha = max(1/step, min_alpha)`)."""

    def __init__(self, model: nn.Module, min_alpha: float = 0.0025) -> None:
        self.min_alpha = float(min_alpha)
        self.shadow: dict[str, torch.Tensor] = {
            k.replace("._orig_mod.", "."): v.detach().clone().float()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        alpha = max(1.0 / max(step, 1), self.min_alpha)
        one_minus = 1.0 - alpha
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            if ck in self.shadow:
                if v.is_floating_point():
                    self.shadow[ck].mul_(one_minus).add_(v.detach().float(), alpha=alpha)
                else:
                    self.shadow[ck].copy_(v.detach())
            else:
                self.shadow[ck] = v.detach().clone().float() if v.is_floating_point() else v.detach().clone()

    def export_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            out[ck] = self.shadow[ck].detach().cpu().to(v.dtype)
        return out

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device, dtype=self.shadow[k].dtype))
            else:
                self.shadow[k] = v.clone()


class NorMuonV4Optimizer:
    """NorMuon V4 para matrices 2D separadas (Q/K/V/O/MLP) y expertos MoE 3D + AdamW desacoplado."""

    def __init__(
        self,
        model: nn.Module,
        batch: int = 64,
        muon_lr: float = 0.016,
        emb_lr: float = 0.009,
        pairs_lr: float = 0.008,
        head_lr: float = 0.0018,
        scalar_lr: float = 0.008,
        router_lr: float = 0.0025,
        muon_wd: float = 0.02,
        emb_wd: float = 0.0,
        pairs_wd: float = 0.0,
        head_wd: float = 0.1,
        normuon_beta2: float = 0.95,
        normuon_power: float = 0.25,
        cautious_wd: bool = True,
        warmup_steps: int = 30,
        momentum_ramp: int = 400,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",  # "sqrt" | "linear" | "cosine"
        lr_floor: float = 0.02,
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

        # Agrupa matrices 2D por (m, n, reduce_dim): col-wise (-2) en expansión MLP, row-wise (-1) en el resto
        self.groups_2d: dict[tuple[int, int, int], list[nn.Parameter]] = {}
        # Expertos MoE 3D [E, in_dim, out_dim] con su reduce_dim
        self.params_3d: list[tuple[nn.Parameter, int]] = []
        adam_buckets: dict[tuple[float, float], list[nn.Parameter]] = {}

        seen: set[int] = set()
        for raw_name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            name = raw_name.replace("._orig_mod.", ".")

            is_moe_3d = p.ndim == 3 and (name.endswith(".w_up") or name.endswith(".w_down"))
            is_backbone_2d = (
                p.ndim == 2
                and name.startswith("layers.")
                and not any(
                    x in name
                    for x in ("router", "ple_emb", "ple_proj", "ple_gate", "canon_", ".act.coeff", "expert_act.coeff")
                )
            )

            if is_moe_3d:
                # w_up: [E, D, H] (expansión -> reduce sobre D=-2); w_down: [E, H, D] (proyección -> reduce sobre H=-2 o D=-1)
                # En formato [E, in, out], columna de salida es -1 (out) y fila de entrada es -2 (in):
                # PR #67 NorMuon V4: promediar varianza sobre la dimensión de entrada en expansión (-2), y sobre entrada en down (-2) ->
                # en nn.Linear [out, in], col-wise en up es reducir dim 0 (out -> [1, in]) o dim -2; row-wise es reducir dim -1 (in -> [out, 1]).
                # Para w_up [E, D, H] (= transpose de [H, D]): col-wise de [H, D] equivale a reducir dim -1 (H) -> [E, D, 1]!
                # Para w_down [E, H, D] (= transpose de [D, H]): row-wise de [D, H] equivale a reducir dim -2 (H) -> [E, 1, D]!
                rdim = -1 if name.endswith(".w_up") else -2
                self.params_3d.append((p, rdim))
            elif is_backbone_2d:
                # nn.Linear [out, in]: MLP expansion (.up.weight) usa col-wise (-2 -> [1, in]); resto usa row-wise (-1 -> [out, 1])
                rdim = -2 if name.endswith(".up.weight") else -1
                self.groups_2d.setdefault((p.shape[0], p.shape[1], rdim), []).append(p)
            else:
                if name == "tokens.weight":
                    key = (emb_lr, emb_wd)
                elif (
                    "lex_v3_embs" in name
                    or "ple_emb" in name
                    or any(tok in name for tok in (".t2_", ".t3_", ".t4_", ".ts_", ".tr2", ".tr3"))
                ):
                    key = (pairs_lr, pairs_wd)
                elif (
                    p.ndim != 2
                    or "canon_" in name
                    or "dw_weight" in name
                    or ".coeff" in name
                    or name in ("ptr_dist_bias", "ptr_lex_bias", "unet_scales", "suf_stat_gate.weight", "rosa_gate.weight")
                ):
                    key = (scalar_lr, 0.0)
                elif "router" in name:
                    key = (router_lr, 0.0)
                else:
                    wd = 0.0 if any(x in name for x in ("gate", "out_gate", "lex_v3_gates", "ple_gate")) else head_wd
                    key = (head_lr, wd)
                adam_buckets.setdefault(key, []).append(p)

        use_cuda = next(model.parameters()).is_cuda
        beta2 = 0.96 ** (batch / 100.0)
        self.adam = torch.optim.AdamW(
            [
                {"params": ps, "lr": lr, "peak": lr, "weight_decay": wd}
                for (lr, wd), ps in adam_buckets.items()
            ],
            betas=(0.9, beta2),
            fused=use_cuda,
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
        """FLOPs exactos de Newton-Schulz en 2D (NS5) y expertos MoE 3D (NS3) por paso."""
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

    def _schedule_scale(self, step_idx: int, total_steps: int) -> float:
        warm = min((step_idx + 1) / max(self.warmup_steps, 1), 1.0)
        if step_idx < self.warmup_steps:
            return warm
        decay_steps = max(1, int(round(total_steps * self.decay_frac)))
        decay_start = max(self.warmup_steps, total_steps - decay_steps)
        if step_idx < decay_start:
            return 1.0
        prog = min(1.0, (step_idx - decay_start) / max(1, total_steps - 1 - decay_start))
        if self.decay_shape == "sqrt":
            rem = 1.0 - math.sqrt(prog)
        elif self.decay_shape == "cosine":
            rem = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            rem = 1.0 - prog
        return self.lr_floor + (1.0 - self.lr_floor) * rem

    @torch.no_grad()
    def step(self, step_idx: int, total_steps: int) -> float:
        scale = self._schedule_scale(step_idx, total_steps)
        for pg in self.adam.param_groups:
            pg["lr"] = pg["peak"] * scale
        self.adam.step()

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
            # Pesos 3D MoE están en formato [E, in_dim, out_dim]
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
            "buffers_2d": [b.cpu() for b in self.buffers_2d],
            "v_2d": [v.cpu() for v in self.v_2d],
            "buffers_3d": [b.cpu() for b in self.buffers_3d],
            "v_3d": [v.cpu() for v in self.v_3d],
        }

    def load_state_dict(self, sd: dict[str, object]) -> None:
        self.adam.load_state_dict(sd["adam"])  # type: ignore[arg-type]
        for dst, src in zip(self.buffers_2d, sd["buffers_2d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_2d, sd["v_2d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.buffers_3d, sd["buffers_3d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v_3d, sd["v_3d"], strict=True):  # type: ignore[arg-type]
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
