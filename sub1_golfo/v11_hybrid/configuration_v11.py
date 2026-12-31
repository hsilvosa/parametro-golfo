"""Configuración HF autocontenida para Sub1-V11 (Híbrido SWA-128/Global + DeepSeek mHC + MoE-128 + Engram-to-Logits)."""

from __future__ import annotations

from transformers import PretrainedConfig


class Sub1V11Config(PretrainedConfig):
    model_type = "sub1_v11"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 20,
        intermediate_size: int = 1536,
        # Atención híbrida desacoplada: Q=384 / KV=128 (GQA 6/2, dh=64), 14x SWA-128 + 6x Global
        num_attention_heads: int = 6,
        num_key_value_heads: int = 2,
        head_dim: int = 64,
        swa_window: int = 128,
        global_attn_layers: list[int] | None = None,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        tie_word_embeddings: bool = False,
        use_cache: bool = False,
        # DeepSeek mHC (Birkhoff polytope) o Moonshot Block-AttnRes (atención residual en profundidad) + atención
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 5,
        attnres_block_size: int = 0,
        xsa: bool = True,
        head_gate: bool = True,
        init_attn_gain: float = 1.5,
        intra_doc_mask: bool = True,
        value_residual: bool = True,
        readout_skip: bool = True,
        canon_conv_kernel: int = 8,
        # MoE ultra-fino (128x160 top-6) + experto compartido con compuerta + Spline-KAN7
        ffn_act: str = "splinekan",
        num_experts: int = 128,
        experts_per_token: int = 6,
        moe_expert_dim: int = 160,
        moe_shared_dim: int = 576,
        moe_shared_gated: bool = True,
        moe_layers: list[int] | None = None,
        moe_aux_weight: float = 0.005,
        # Memoria léxica y morfológica multi-profundidad
        lag2: bool = True,
        lex_v6_tables: int = 10,
        lex_v6_buckets: int = 262144,
        lex_v6_dim: int = 96,
        morph_dim: int = 48,
        rosa_layer0: bool = True,
        rosa_mid_layer: int = -1,
        engram_enabled: bool = True,
        engram_layers: list[int] | None = None,
        engram_post_backbone: bool = True,
        engram_dim: int = 24,
        engram_buckets_2g: int = 65521,
        engram_buckets_3g: int = 131071,
        engram_buckets_4g: int = 131063,
        engram_buckets_skip: int = 65519,
        engram_raw_2g: int = 65521,
        engram_raw_3g: int = 131059,
        engram_conv_kernel: int = 4,
        ple_dim: int = 48,
        # Innovación V11: cabeza bilineal directa Engram-to-Logits (rompe cuello de botella rango-512)
        engram_logit_dim: int = 64,
        engram_logit_buckets: int = 131071,
        engram_logit_table_dim: int = 16,
        # Salida adaptativa de 11 ramas: gen + 4x32 puntero (cabeza 3 inducción j+1) + 5 sufijos KN 1..16g + canon
        pointer_heads: int = 4,
        pointer_dim: int = 32,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        pointer_null_key: bool = True,
        pointer_mid_layer: int = -1,
        pointer_induction_head: bool = True,
        canon_suffix_branch: bool = True,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.swa_window = int(swa_window)
        if global_attn_layers is not None:
            self.global_attn_layers = list(global_attn_layers)
        elif self.swa_window > 0:
            # 1 de cada ~3 capas es global, siempre incluyendo la última capa
            step = max(2, self.num_hidden_layers // 6)
            g = list(range(step - 1, self.num_hidden_layers, step))
            if (self.num_hidden_layers - 1) not in g:
                g.append(self.num_hidden_layers - 1)
            self.global_attn_layers = sorted(set(g))
        else:
            self.global_attn_layers = list(range(self.num_hidden_layers))

        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)

        self.mhc_streams = int(mhc_streams)
        self.mhc_sinkhorn_iters = int(mhc_sinkhorn_iters)
        self.attnres_block_size = int(attnres_block_size)
        self.xsa = bool(xsa)
        self.head_gate = bool(head_gate)
        self.init_attn_gain = float(init_attn_gain)
        self.intra_doc_mask = bool(intra_doc_mask)
        self.value_residual = bool(value_residual)
        self.readout_skip = bool(readout_skip)
        self.canon_conv_kernel = int(canon_conv_kernel)

        self.ffn_act = str(ffn_act)
        self.num_experts = int(num_experts)
        self.experts_per_token = int(experts_per_token)
        self.moe_expert_dim = int(moe_expert_dim)
        self.moe_shared_dim = int(moe_shared_dim)
        self.moe_shared_gated = bool(moe_shared_gated)
        self.moe_layers = (
            list(moe_layers)
            if moe_layers is not None
            else (list(range(self.num_hidden_layers)) if self.num_experts > 0 else [])
        )
        self.moe_aux_weight = float(moe_aux_weight)

        self.lag2 = bool(lag2)
        self.lex_v6_tables = int(lex_v6_tables)
        self.lex_v6_buckets = int(lex_v6_buckets)
        self.lex_v6_dim = int(lex_v6_dim)
        self.morph_dim = int(morph_dim)
        self.rosa_layer0 = bool(rosa_layer0)
        self.rosa_mid_layer = (
            int(rosa_mid_layer) if rosa_mid_layer >= 0 else (self.num_hidden_layers // 2)
        )

        self.engram_enabled = bool(engram_enabled)
        if engram_layers is not None:
            self.engram_layers = list(engram_layers)
        elif engram_enabled:
            if self.num_hidden_layers >= 18:
                self.engram_layers = [3, 8, 13, self.num_hidden_layers - 2]
            else:
                self.engram_layers = [2, self.num_hidden_layers // 2, self.num_hidden_layers - 2]
        else:
            self.engram_layers = []
        self.engram_post_backbone = bool(engram_post_backbone)
        self.engram_dim = int(engram_dim)
        self.engram_buckets_2g = int(engram_buckets_2g)
        self.engram_buckets_3g = int(engram_buckets_3g)
        self.engram_buckets_4g = int(engram_buckets_4g)
        self.engram_buckets_skip = int(engram_buckets_skip)
        self.engram_raw_2g = int(engram_raw_2g)
        self.engram_raw_3g = int(engram_raw_3g)
        self.engram_conv_kernel = int(engram_conv_kernel)
        self.ple_dim = int(ple_dim)

        self.engram_logit_dim = int(engram_logit_dim)
        self.engram_logit_buckets = int(engram_logit_buckets)
        self.engram_logit_table_dim = int(engram_logit_table_dim)

        self.pointer_heads = int(pointer_heads)
        self.pointer_dim = int(pointer_dim)
        self.pointer_scale = float(pointer_scale)
        self.pointer_dist_buckets = int(pointer_dist_buckets)
        self.pointer_null_key = bool(pointer_null_key)
        self.pointer_mid_layer = (
            int(pointer_mid_layer) if pointer_mid_layer >= 0 else max(0, self.num_hidden_layers // 2 - 1)
        )
        self.pointer_induction_head = bool(pointer_induction_head)
        self.canon_suffix_branch = bool(canon_suffix_branch)
        self.z_loss_weight = float(z_loss_weight)
        self.logit_calib = bool(logit_calib)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )


Sub1V11Config.register_for_auto_class()
