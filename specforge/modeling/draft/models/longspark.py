"""Bind the LongSpark decoder to canonical target tables."""

import torch
from ..longspark import LongSparkConfig, LongSparkDraftModel as LongSparkDecoder
from ..pretrained import DraftPreTrainedModel
from .registry import register_draft_model
from .tokens import build_token_modules


@register_draft_model
class LongSparkDraftModel(DraftPreTrainedModel):
    _no_split_modules = ["LongSparkDecoderLayer"]

    def __init__(self, config, *, backend="eager", device=None, dtype=None):
        super().__init__(config)
        draft = config.draft
        spec = draft.spec_config
        attn = next(iter(draft.attention_configs.values()))
        mlp = next(iter(draft.mlp_configs.values()))
        decoder_config = LongSparkConfig(
            hidden_size=draft.hidden_size,
            intermediate_size=mlp.intermediate_size,
            num_hidden_layers=draft.num_hidden_layers,
            num_attention_heads=attn.num_attention_heads,
            num_key_value_heads=attn.num_key_value_heads,
            head_dim=attn.head_dim,
            vocab_size=draft.vocab_size,
            target_layer_ids=spec.target_features.target_layer_ids,
            block_size=spec.block.block_size,
            mask_token_id=spec.mask_token,
            global_memory_slots=spec.global_memory_slots,
            recent_kv_window=spec.recent_kv_window,
            markov_rank=spec.markov_rank,
            rope_theta=draft.rope_parameters.rope_theta,
            rms_norm_eps=draft.norm_config.eps,
            initializer_range=draft.initializer_range,
            gradient_checkpointing=False,
        )
        with torch.device(device or "cpu"):
            self.decoder = LongSparkDecoder(decoder_config).to(dtype=dtype)
        self.embed_tokens, self.lm_head = build_token_modules(
            draft, device=device, dtype=dtype
        )
        self.post_init()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.decoder.config.qwen_gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.decoder.config.qwen_gradient_checkpointing = False

    def forward(self, *args, **kwargs):
        return self.decoder(*args, **kwargs)
