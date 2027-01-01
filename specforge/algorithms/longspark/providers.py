"""LongSpark data contract."""

from . import BLOCK_SIZE


def eligible(loss_mask):
    from .sampling import has_trainable_block

    return has_trainable_block(loss_mask, BLOCK_SIZE)
