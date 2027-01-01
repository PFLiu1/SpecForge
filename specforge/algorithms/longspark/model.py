"""LongSpark objective and training wrapper."""

import torch
from torch import nn
from torch.nn import functional as F

from .chunking import checkpointed_chunk_reduce
from .sampling import sample_anchors

# Stream vocabulary rows with online softmax statistics. Keep the BF16 head
# and Markov projections separate so their sum is accumulated in FP32.
try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs fall back to PyTorch.
    triton = None
    tl = None


_FUSED_LOSS_ANCHOR_CHUNK = 128
_FUSED_LOSS_FWD_BLOCK = 4096
_FUSED_LOSS_BWD_BLOCK = 2048


if triton is not None:

    @triton.jit
    def _ce_l1_forward_kernel(
        draft_ptr,
        bias_ptr,
        teacher_ptr,
        label_ptr,
        stats_ptr,
        ce_ptr,
        l1_ptr,
        correct_ptr,
        VOCAB_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_start = row * VOCAB_SIZE
        label = tl.load(label_ptr + row)

        max_draft = float("-inf")
        max_teacher = float("-inf")
        sum_draft = 0.0
        sum_teacher = 0.0
        best_idx = 0

        for col_start in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            offsets = row_start + cols
            draft_val = tl.load(draft_ptr + offsets, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            draft_val += tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            teacher_val = tl.load(
                teacher_ptr + offsets, mask=mask, other=-float("inf")
            ).to(tl.float32)

            local_max, local_idx = tl.max(draft_val, axis=0, return_indices=True)
            best_idx = tl.where(local_max > max_draft, col_start + local_idx, best_idx)
            next_max_draft = tl.maximum(max_draft, local_max)
            next_max_teacher = tl.maximum(max_teacher, tl.max(teacher_val, axis=0))
            sum_draft = sum_draft * tl.exp(max_draft - next_max_draft) + tl.sum(
                tl.exp(draft_val - next_max_draft), axis=0
            )
            sum_teacher = sum_teacher * tl.exp(max_teacher - next_max_teacher) + tl.sum(
                tl.exp(teacher_val - next_max_teacher), axis=0
            )
            max_draft = next_max_draft
            max_teacher = next_max_teacher

        safe_label = tl.where((label >= 0) & (label < VOCAB_SIZE), label, 0)
        target_offset = row_start + safe_label
        target_logit = tl.load(draft_ptr + target_offset).to(tl.float32) + tl.load(
            bias_ptr + target_offset
        ).to(tl.float32)
        ce_val = tl.where(
            label == -100, 0.0, tl.log(sum_draft) - (target_logit - max_draft)
        )
        tl.store(ce_ptr + row, ce_val)
        tl.store(correct_ptr + row, best_idx == label)

        l1_distance = 0.0
        sign_dot_q = 0.0
        for col_start in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < VOCAB_SIZE
            offsets = row_start + cols
            draft_val = tl.load(draft_ptr + offsets, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            draft_val += tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            teacher_val = tl.load(
                teacher_ptr + offsets, mask=mask, other=-float("inf")
            ).to(tl.float32)
            q = tl.exp(draft_val - max_draft) / sum_draft
            p = tl.exp(teacher_val - max_teacher) / sum_teacher
            l1_distance += tl.sum(tl.abs(q - p), axis=0)
            sign_dot_q += tl.sum(tl.where(q > p, q, tl.where(q < p, -q, 0.0)), axis=0)

        tl.store(l1_ptr + row, l1_distance)
        tl.store(stats_ptr + row * 5, max_draft)
        tl.store(stats_ptr + row * 5 + 1, sum_draft)
        tl.store(stats_ptr + row * 5 + 2, max_teacher)
        tl.store(stats_ptr + row * 5 + 3, sum_teacher)
        tl.store(stats_ptr + row * 5 + 4, sign_dot_q)

    @triton.jit
    def _ce_l1_backward_kernel(
        draft_ptr,
        bias_ptr,
        teacher_ptr,
        label_ptr,
        stats_ptr,
        grad_ce_ptr,
        grad_l1_ptr,
        grad_out_ptr,
        VOCAB_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < VOCAB_SIZE
        offsets = row * VOCAB_SIZE + cols

        label = tl.load(label_ptr + row)
        max_draft = tl.load(stats_ptr + row * 5)
        sum_draft = tl.load(stats_ptr + row * 5 + 1)
        max_teacher = tl.load(stats_ptr + row * 5 + 2)
        sum_teacher = tl.load(stats_ptr + row * 5 + 3)
        sign_dot_q = tl.load(stats_ptr + row * 5 + 4)

        draft_val = tl.load(draft_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        draft_val += tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        teacher_val = tl.load(teacher_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        q = tl.exp(draft_val - max_draft) / sum_draft
        p = tl.exp(teacher_val - max_teacher) / sum_teacher
        sign = tl.where(q > p, 1.0, tl.where(q < p, -1.0, 0.0))

        grad_ce = tl.where(label == -100, 0.0, tl.load(grad_ce_ptr + row))
        grad_l1 = tl.load(grad_l1_ptr + row)
        grad = grad_ce * (q - (cols == label).to(tl.float32))
        grad += grad_l1 * q * (sign - sign_dot_q)
        tl.store(grad_out_ptr + offsets, grad, mask=mask)


class _FusedCEL1(torch.autograd.Function):
    """Fused full-vocabulary CE + L1(p, q) without materializing FP32 logits."""

    @staticmethod
    def forward(ctx, draft_logits, markov_bias, teacher_logits, labels):
        draft_logits = draft_logits.contiguous()
        markov_bias = markov_bias.contiguous()
        teacher_logits = teacher_logits.contiguous()
        labels = labels.contiguous()
        num_rows = labels.numel()
        vocab_size = draft_logits.size(-1)
        stats = draft_logits.new_empty((num_rows, 5), dtype=torch.float32)
        ce, l1, correct = stats.new_empty((3, *labels.shape)).unbind()
        with torch.cuda.device(draft_logits.device):
            _ce_l1_forward_kernel[(num_rows,)](
                draft_logits,
                markov_bias,
                teacher_logits,
                labels,
                stats,
                ce,
                l1,
                correct,
                VOCAB_SIZE=vocab_size,
                BLOCK_SIZE=_FUSED_LOSS_FWD_BLOCK,
                num_warps=8,
            )
        ctx.save_for_backward(draft_logits, markov_bias, teacher_logits, labels, stats)
        ctx.mark_non_differentiable(correct)
        return ce, l1, correct

    @staticmethod
    def backward(ctx, grad_ce, grad_l1, _):
        draft_logits, markov_bias, teacher_logits, labels, stats = ctx.saved_tensors
        vocab_size = draft_logits.size(-1)
        grad = torch.empty_like(draft_logits)
        grid = (labels.numel(), triton.cdiv(vocab_size, _FUSED_LOSS_BWD_BLOCK))
        with torch.cuda.device(draft_logits.device):
            _ce_l1_backward_kernel[grid](
                draft_logits,
                markov_bias,
                teacher_logits,
                labels,
                stats,
                grad_ce.contiguous(),
                grad_l1.contiguous(),
                grad,
                VOCAB_SIZE=vocab_size,
                BLOCK_SIZE=_FUSED_LOSS_BWD_BLOCK,
            )
        return grad, grad, None, None


def objective(draft_logits, teacher_logits, labels, *, ce_weight, l1_weight, gamma):
    """Position-weighted ``ce_weight * CE + l1_weight * L1(teacher, draft)``.

    CE uses the dataset labels; L1 is the distance between the teacher and draft
    probability distributions over the full vocabulary. Position ``k`` (0-based)
    in the draft block is weighted by ``exp(-k / gamma)``, or uniformly when
    ``gamma`` is ``None``.
    """
    if (
        draft_logits.shape != teacher_logits.shape
        or draft_logits.shape[:-1] != labels.shape
    ):
        raise ValueError("draft, teacher and label shapes disagree")
    if gamma is not None and gamma <= 0:
        raise ValueError("loss_decay_gamma must be positive")
    ce = F.cross_entropy(
        draft_logits.float().reshape(-1, draft_logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    p = F.softmax(teacher_logits.float(), dim=-1).detach()
    q = F.softmax(draft_logits.float(), dim=-1)
    l1 = (q - p).abs().sum(dim=-1)
    correct = draft_logits.detach().argmax(dim=-1).eq(labels).float()
    return _reduce(ce, l1, correct, labels, ce_weight, l1_weight, gamma)


def _reduce(ce, l1, correct, labels, ce_weight, l1_weight, gamma):
    positions = torch.arange(labels.shape[1], device=labels.device, dtype=torch.float32)
    if gamma is None:
        weights = torch.ones_like(positions)[None, :].expand_as(ce)
    else:
        weights = torch.exp(-positions / gamma)[None, :].expand_as(ce)
    numerator = ((ce_weight * ce + l1_weight * l1) * weights).sum()
    denominator = weights.sum()
    with torch.no_grad():
        accepted = correct.cumprod(dim=1).sum(dim=1)
        n = correct.new_tensor(labels.shape[0])
        ratios = {
            "hard_ce": ((ce * weights).sum(), denominator),
            "probability_l1": ((l1 * weights).sum(), denominator),
            "accuracy": (correct.sum(), correct.new_tensor(correct.numel())),
            "prefix_acceptance": (accepted.sum(), n),
        }
        for position in range(labels.shape[1]):
            ratios[f"accuracy_position_{position + 1}"] = (
                correct[:, position].sum(),
                n,
            )
            ratios[f"overlap_position_{position + 1}"] = (
                (1.0 - 0.5 * l1[:, position]).sum(),
                n,
            )
    return numerator, denominator.detach(), ratios


class FrozenFinalNorm(nn.Module):
    def __init__(self, weight, epsilon):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = float(epsilon)

    def forward(self, value):
        return F.rms_norm(value, (value.shape[-1],), self.weight, self.variance_epsilon)


class LongSparkTrainingModel(nn.Module):
    def __init__(
        self,
        draft_model,
        embed_tokens,
        lm_head,
        final_norm,
        *,
        num_anchors,
        ce_weight,
        l1_weight,
        gamma,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.embed_tokens = embed_tokens.eval().requires_grad_(False)
        self.lm_head = lm_head.eval().requires_grad_(False)
        self.final_norm = final_norm.eval().requires_grad_(False)
        self.num_anchors = num_anchors
        self.ce_weight = ce_weight
        self.l1_weight = l1_weight
        self.gamma = gamma

    def forward(
        self,
        input_ids,
        loss_mask,
        hidden_states,
        target_last_hidden_states,
        target_keys,
        target_values,
        anchor_generator=None,
    ):
        """Return ``(loss numerator, loss denominator, metric ratios)``.

        Capture tensors are token-major: K/V are
        ``[batch, tokens, layers, kv_heads, head_dim]``.
        """
        config = self.draft_model.config
        batch, length = input_ids.shape
        expected_kv = (
            batch,
            length,
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
        )
        if target_keys.shape != expected_kv or target_values.shape != expected_kv:
            raise ValueError(f"target K/V must be token-major with shape {expected_kv}")
        if hidden_states.shape != (
            batch,
            length,
            config.num_hidden_layers * config.hidden_size,
        ):
            raise ValueError(
                "selected target hidden-state shape does not match the draft"
            )
        if target_last_hidden_states.shape != (batch, length, config.hidden_size):
            raise ValueError(
                "teacher final hidden states must be post-norm [batch, tokens, hidden]"
            )
        anchors = sample_anchors(
            input_ids,
            loss_mask,
            num_anchors=self.num_anchors,
            block_size=config.block_size,
            generator=anchor_generator,
        )
        source, position = anchors.source_indices, anchors.positions
        selected_hidden = hidden_states.reshape(
            batch, length, config.num_hidden_layers, config.hidden_size
        )[source, position - 1].detach()
        states = self.draft_model(
            keys=target_keys.detach().permute(0, 2, 3, 1, 4),
            values=target_values.detach().permute(0, 2, 3, 1, 4),
            source_indices=source,
            anchor_positions=position,
            current_hidden_states=selected_hidden,
            current_token_ids=anchors.current_tokens,
            target_embed_tokens=self.embed_tokens,
        )
        previous = torch.cat(
            [anchors.current_tokens[:, None], anchors.labels[:, :-1]], dim=1
        )
        with torch.no_grad():
            teacher_positions = (
                position[:, None]
                + torch.arange(config.block_size, device=input_ids.device)[None, :]
            )
            teacher_hidden = target_last_hidden_states[
                source[:, None], teacher_positions
            ]
        return self.chunked_loss(states, previous, teacher_hidden, anchors.labels)

    def chunked_loss(self, states, previous, teacher_hidden, labels):
        """Stream 128 anchors and recompute probabilities in backward.

        CUDA keeps BF16 projection outputs and five FP32 statistics per row.
        Other paths checkpoint both projections and sum additive metrics.
        """
        if (
            triton is not None
            and states.is_cuda
            and states.dtype == self.lm_head.weight.dtype == torch.bfloat16
            and self.draft_model.markov_head.markov_w2.weight.dtype == torch.bfloat16
        ):
            if self.gamma is not None and self.gamma <= 0:
                raise ValueError("loss_decay_gamma must be positive")
            weight = self.lm_head.weight
            torch._assert_async(
                ((labels == -100) | ((labels >= 0) & (labels < weight.size(0)))).all(),
                "LongSpark label outside vocabulary",
            )
            # One BF16 bias GEMM keeps the W2 gradient reduction in baseline order.
            biases = self.draft_model.markov_head.compute_step_bias(previous, None)
            chunks = []
            for start in range(0, len(states), _FUSED_LOSS_ANCHOR_CHUNK):
                chunk_slice = slice(start, start + _FUSED_LOSS_ANCHOR_CHUNK)
                normalized = self.final_norm(
                    states[chunk_slice].to(self.final_norm.weight.dtype)
                )
                draft_chunk = F.linear(
                    normalized.to(states.dtype).to(weight.dtype), weight
                )
                teacher_chunk = F.linear(
                    teacher_hidden[chunk_slice].detach().to(weight.dtype), weight
                )
                chunks.append(
                    _FusedCEL1.apply(
                        draft_chunk,
                        biases[chunk_slice],
                        teacher_chunk,
                        labels[chunk_slice],
                    )
                )
            ce, l1, correct = (torch.cat(parts) for parts in zip(*chunks))
            return _reduce(
                ce, l1, correct, labels, self.ce_weight, self.l1_weight, self.gamma
            )

        keys = ["hard_ce", "probability_l1", "accuracy", "prefix_acceptance"]
        for i in range(1, labels.shape[1] + 1):
            keys.extend((f"accuracy_position_{i}", f"overlap_position_{i}"))

        def terms(states_chunk, previous_chunk, teacher_chunk, labels_chunk):
            logits = self.draft_model.project_logits(
                states_chunk,
                target_final_norm=self.final_norm,
                target_lm_head=self.lm_head,
                previous_token_ids=previous_chunk,
            )
            with torch.no_grad():
                teacher_logits = F.linear(
                    teacher_chunk.to(self.lm_head.weight.dtype), self.lm_head.weight
                )
            num, den, ratios = objective(
                logits,
                teacher_logits,
                labels_chunk,
                ce_weight=self.ce_weight,
                l1_weight=self.l1_weight,
                gamma=self.gamma,
            )
            return num, den, torch.stack([v for key in keys for v in ratios[key]])

        num, den, metrics = checkpointed_chunk_reduce(
            terms,
            states,
            previous,
            teacher_hidden,
            labels,
            chunk_size=_FUSED_LOSS_ANCHOR_CHUNK,
        )
        ratios = {
            key: (metrics[2 * i], metrics[2 * i + 1]) for i, key in enumerate(keys)
        }
        return num, den, ratios
