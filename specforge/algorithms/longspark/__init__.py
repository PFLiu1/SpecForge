"""LongSpark: draft-KV-free parallel drafting over captured target K/V."""

FEATURES = (
    "input_ids",
    "loss_mask",
    "hidden_states",
    "target_last_hidden_states",
    "target_keys",
    "target_values",
)

# The canonical LongSpark spec enforces this block size for the dataset filter.
BLOCK_SIZE = 7
