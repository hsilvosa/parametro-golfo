"""Configuración HF autocontenida para Sub1-V11 con memoria causal unificada de corpus (3..20g exactos)."""

from __future__ import annotations

try:
    from .configuration_v11 import Sub1V11Config
except ImportError:
    from sub1_golfo.v11_hybrid.configuration_v11 import Sub1V11Config


class Sub1V11MemConfig(Sub1V11Config):
    model_type = "sub1_v11_mem"

    def __init__(
        self,
        mem_enabled: bool = True,
        mem_corpus_len: int = 0,
        mem_sa_len: int = 0,
        mem_max_depth: int = 20,
        mem_hot_thresh: int = 48,
        mem_hot_topk: int = 24,
        mem_hot_shapes: dict[str, list[int]] | None = None,
        mem_gate_hidden: int = 64,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.mem_enabled = bool(mem_enabled)
        self.mem_corpus_len = int(mem_corpus_len)
        self.mem_sa_len = int(mem_sa_len)
        self.mem_max_depth = int(mem_max_depth)
        self.mem_hot_thresh = int(mem_hot_thresh)
        self.mem_hot_topk = int(mem_hot_topk)
        # Mapa {"3": [n_entries, n_items], ..., "7": [n_entries, n_items]}
        self.mem_hot_shapes = (
            {str(k): [int(v[0]), int(v[1])] for k, v in mem_hot_shapes.items()}
            if mem_hot_shapes is not None
            else {str(n): [0, 0] for n in (3, 4, 5, 6, 7)}
        )
        self.mem_gate_hidden = int(mem_gate_hidden)


Sub1V11MemConfig.register_for_auto_class()
