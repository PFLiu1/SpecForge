"""LongSpark captures the final post-norm state in addition to ordinary taps."""

from dataclasses import dataclass

from .._validation import positive_int
from .base import ArchitectureSpec
from .block import DraftOnlyBlockSpec
from .constraints import validate_target_context
from .features import TargetFeatureSpec


@dataclass(frozen=True, kw_only=True)
class LongSparkSpec(ArchitectureSpec):
    block: DraftOnlyBlockSpec
    target_features: TargetFeatureSpec
    markov_rank: int
    global_memory_slots: int
    recent_kv_window: int

    def __post_init__(self):
        for name in ("markov_rank", "global_memory_slots", "recent_kv_window"):
            positive_int(name, getattr(self, name))
        if self.block.block_size != 7:
            raise ValueError("LongSpark requires block_size=7")

    @property
    def protocol(self):
        return self.block

    @property
    def mask_token(self):
        return self.target_features.mask_token_id

    def validate_target(self, target):
        if target.get("model_type") != "qwen3":
            raise ValueError("LongSpark supports Qwen3 only")
        if self.target_features.hidden_size != target["hidden_size"]:
            raise ValueError("LongSpark hidden_size must match target")
        if self.target_features.target_layer_ids[-1] != target["num_hidden_layers"] - 1:
            raise ValueError("target_layer_ids must end with the final target layer")


def validate_longspark(config):
    validate_target_context(config)
    if set(config.target_bindings) != {"embed_tokens", "lm_head"}:
        raise ValueError("LongSpark needs frozen target embeddings and head")
    if (
        len(config.spec_config.target_features.target_layer_ids)
        != config.num_hidden_layers
    ):
        raise ValueError("one draft layer is required per selected target layer")
    if len(config.attention_configs) != 1 or len(config.mlp_configs) != 1:
        raise ValueError("LongSpark requires uniform Qwen3 layers")
