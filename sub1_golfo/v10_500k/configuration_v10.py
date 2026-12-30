"""Configuración HF autocontenida para Sub1-V10 (régimen estricto <= 500.000 filas distintas de Minigolfo)."""

from __future__ import annotations

from transformers import PretrainedConfig


class Sub1V10Config(PretrainedConfig):
    model_type = "sub1_v10"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 18,
        intermediate_size: int = 1920,
        # Atención desacoplada (p. ej. Q=512 / KV=256 en d=640 -> GQA 8/4, dh=64)
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: int = 64,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        tie_word_embeddings: bool = False,
        use_cache: bool = False,
        # Atención, máscara intra-doc y residuales
        xsa: bool = True,
        head_gate: bool = True,
        init_attn_gain: float = 1.5,
        intra_doc_mask: bool = True,
        input_mix_skip: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        readout_skip: bool = True,
        canon_conv_kernel: int = 8,
        # MoE fino con experto compartido con compuerta + Spline-KAN7
        ffn_act: str = "splinekan",
        num_experts: int = 32,
        experts_per_token: int = 3,
        moe_expert_dim: int = 384,
        moe_shared_dim: int = 1024,
        moe_shared_gated: bool = True,
        moe_layers: list[int] | None = None,
        moe_aux_weight: float = 0.005,
        # Memoria léxica capa 0: lex_v6 (10 tablas coprimas UTF-8 ByteLevel + morfología 3/4-char) + ROSA-2
        lag2: bool = True,
        lex_v6_tables: int = 10,
        lex_v6_buckets: int = 262144,
        lex_v6_dim: int = 96,
        rosa_layer0: bool = True,
        rosa_mid_layer: int = -1,  # >= 0 habilita ROSA-2 contextual h_{j+1} en capa media
        # Memoria condicional multi-profundidad (DeepSeek Engram + PLE)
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
        # Salida adaptativa de 11 ramas: gen + 4x32 ptr multicapa + 5 sufijos con descuento aprendido + 1 canon sufijo
        pointer_heads: int = 4,
        pointer_dim: int = 32,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        pointer_null_key: bool = True,
        pointer_mid_layer: int = -1,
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
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)

        self.xsa = bool(xsa)
        self.head_gate = bool(head_gate)
        self.init_attn_gain = float(init_attn_gain)
        self.intra_doc_mask = bool(intra_doc_mask)
        self.input_mix_skip = bool(input_mix_skip)
        self.value_residual = bool(value_residual)
        self.unet_skips = bool(unet_skips)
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
        self.rosa_layer0 = bool(rosa_layer0)
        self.rosa_mid_layer = (
            int(rosa_mid_layer)
            if rosa_mid_layer >= 0
            else (self.num_hidden_layers // 2)
        )

        self.engram_enabled = bool(engram_enabled)
        self.engram_layers = (
            list(engram_layers)
            if engram_layers is not None
            else ([2, 7, 12, 16] if (engram_enabled and self.num_hidden_layers >= 18) else ([1, 5, 9, 12] if engram_enabled else []))
        )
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

        self.pointer_heads = int(pointer_heads)
        self.pointer_dim = int(pointer_dim)
        self.pointer_scale = float(pointer_scale)
        self.pointer_dist_buckets = int(pointer_dist_buckets)
        self.pointer_null_key = bool(pointer_null_key)
        self.pointer_mid_layer = (
            int(pointer_mid_layer)
            if pointer_mid_layer >= 0
            else max(0, self.num_hidden_layers // 2 - 1)
        )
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


Sub1V10Config.register_for_auto_class()
