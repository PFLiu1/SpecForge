"""CPU contract tests for LongSpark training."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from specforge.training.canonical import resolve_run
from specforge.config import load_config
from specforge.algorithms.common.providers import ServerCaptureLayout
from specforge.algorithms.longspark import FEATURES
from specforge.algorithms.longspark.model import (
    FrozenFinalNorm,
    LongSparkTrainingModel,
    objective,
)
from specforge.algorithms.longspark.sampling import has_trainable_block, sample_anchors
from specforge.modeling.draft.longspark import LongSparkConfig, LongSparkDraftModel


def tiny_model():
    config = LongSparkConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=48,
        target_layer_ids=[0, 2],
        mask_token_id=47,
        markov_rank=4,
        gradient_checkpointing=False,
    )
    return LongSparkTrainingModel(
        LongSparkDraftModel(config),
        nn.Embedding(48, 16),
        nn.Linear(16, 48, bias=False),
        FrozenFinalNorm(torch.ones(16), 1e-6),
        num_anchors=3,
        ce_weight=0.1,
        l1_weight=0.9,
        gamma=4.0,
    )


def features(length):
    return {
        "input_ids": torch.randint(0, 47, (1, length)),
        "loss_mask": torch.ones(1, length),
        "hidden_states": torch.randn(1, length, 32),
        "target_last_hidden_states": torch.randn(1, length, 16),
        "target_keys": torch.randn(1, length, 2, 2, 4),
        "target_values": torch.randn(1, length, 2, 2, 4),
    }


RECIPE = (
    Path(__file__).resolve().parents[2]
    / "examples/configs/online/disaggregated/external"
    / "qwen3-8b-longspark-disaggregated.yaml"
)


def configured(gamma=4.0):
    return resolve_run(
        load_config(str(RECIPE), overrides=[f"training.weighting.gamma={gamma}"])
    )


def tiny_config(cfg):
    import copy

    raw = copy.deepcopy(cfg.draft)
    raw.update(
        hidden_size=16,
        vocab_size=48,
        draft_vocab_size=48,
        num_hidden_layers=2,
        layer_types=["full_attention"] * 2,
    )
    raw["attention_configs"]["full_attention"].update(
        num_attention_heads=4, num_key_value_heads=2, head_dim=4
    )
    raw["mlp_configs"]["default"]["intermediate_size"] = 32
    raw["spec_config"]["target_features"].update(
        hidden_size=16, target_layer_ids=[0, 2], mask_token_id=47
    )
    raw["spec_config"]["markov_rank"] = 4
    return raw


def canonical_tiny(cfg):
    from specforge.config.draft.codec import parse_draft
    from specforge.modeling.draft.models import build_draft_model
    from specforge.algorithms.objectives.registry import build_objective_model

    draft = build_draft_model(parse_draft(tiny_config(cfg), target_config=None))
    for table in (draft.embed_tokens, draft.lm_head):
        table.load_target_weight(torch.randn(48, 16))
    model = build_objective_model(
        draft,
        name=cfg.training.objective,
        options=cfg.training.objective_options,
        weighting=cfg.training.weighting,
        loss=cfg.training.loss,
        target_head=draft.lm_head,
    )
    model.final_norm = FrozenFinalNorm(torch.ones(16), 1e-6)
    return model


class TestLongSpark(unittest.TestCase):
    """Use TestCase so upstream's unittest discovery actually runs this gate."""

    def test_bundle_binds_target_and_runs_canonical_step(self):
        import json
        import tempfile
        from safetensors.torch import save_file
        from specforge.training.canonical import build_bundle
        from specforge.modeling.draft.models import (
            LongSparkDraftModel as CanonicalDraft,
        )

        cfg, _ = configured()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = dict(
                model_type="qwen3",
                hidden_size=16,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=4,
                vocab_size=48,
                rms_norm_eps=1e-6,
            )
            (root / "config.json").write_text(json.dumps(target))
            weights = {
                "model.embed_tokens.weight": torch.randn(48, 16),
                "lm_head.weight": torch.randn(48, 16),
                "model.norm.weight": torch.rand(16),
            }
            save_file(weights, str(root / "model.safetensors"))
            cfg = cfg.model_copy(
                update={
                    "draft": tiny_config(cfg),
                    "model": cfg.model.model_copy(
                        update={"target_model_path": tmp, "torch_dtype": "float32"}
                    ),
                }
            )
            cfg, registration = resolve_run(cfg, target_config=target)
            with mock.patch(
                "specforge.training.assembly._device", return_value=torch.device("cpu")
            ):
                bundle = build_bundle(cfg, registration, None)
            self.assertEqual(bundle.capture_layers, [0, 2])
            torch.testing.assert_close(
                bundle.model.final_norm.weight, weights["model.norm.weight"]
            )
            self.assertIn(bundle.model.final_norm, bundle.model.frozen_modules)
            result = bundle.model(features(16), step=0, total_steps=1)
            result.loss.backward()
            self.assertTrue(torch.isfinite(result.loss))
            draft = bundle.draft_model
            draft.save_pretrained(root / "draft")
            restored = CanonicalDraft.from_pretrained(root / "draft")
            torch.testing.assert_close(restored.state_dict(), draft.state_dict())

    def test_registration_and_capture_contract(self):
        cfg, registration = configured()
        self.assertEqual(
            registration.spec.feature_contract("streaming", "text").required_tensors,
            set(FEATURES),
        )
        stream = registration.providers.server_streaming_for("text")
        self.assertFalse(registration.providers.offline)
        with self.assertRaisesRegex(KeyError, "offline"):
            registration.spec.feature_contract("offline", "text")
        self.assertEqual(stream.capture_method, "dspark")
        self.assertEqual(
            stream.layout.extra_artifacts,
            (("target_keys", "target_keys"), ("target_values", "target_values")),
        )
        target = SimpleNamespace(
            model_type="qwen3",
            hidden_size=4096,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        )
        self.assertEqual(
            registration.providers.model.resolve_capture_layers(
                cfg, cfg.draft, vars(target)
            ),
            [0, 9, 18, 26, 35],
        )
        target.hidden_size = 5120
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            registration.providers.model.resolve_capture_layers(
                cfg, cfg.draft, vars(target)
            )
        target.hidden_size = 4096
        target.num_hidden_layers = 28
        with self.assertRaisesRegex(ValueError, "target_layer_ids"):
            registration.providers.model.resolve_capture_layers(
                cfg, cfg.draft, vars(target)
            )

    def test_extra_capture_artifacts_cannot_replace_builtin_artifacts(self):
        with self.assertRaises(ValueError):
            ServerCaptureLayout(
                aux_feature="hidden_states",
                last_hidden_feature=None,
                passthrough=(),
                extra_artifacts=(("aux", "keys"),),
            )

    def test_token_major_collation_and_missing_features(self):
        collate = (
            configured()[1].providers.server_streaming_for("text").build_collator()
        )
        a, b = features(12), features(16)
        result = collate([a, b])
        self.assertEqual(result["target_keys"].shape, (2, 16, 2, 2, 4))
        self.assertEqual(result["loss_mask"][0, 12:].sum(), 0)
        del a["target_keys"]
        with self.assertRaisesRegex(KeyError, "target_keys"):
            collate([a])

    def test_anchor_offsets_and_reproducible_random_draws(self):
        ids = torch.arange(30)[None, :]
        mask = torch.zeros_like(ids)
        mask[:, 8:21] = 1
        a, b = [
            sample_anchors(
                ids,
                mask,
                block_size=7,
                num_anchors=4,
                generator=torch.Generator().manual_seed(9),
            )
            for _ in range(2)
        ]
        self.assertTrue(torch.equal(a.positions, b.positions))
        self.assertEqual(a.positions.unique().numel(), 4)
        self.assertTrue(torch.all(a.positions >= 7) and torch.all(a.positions <= 13))
        self.assertTrue(torch.equal(a.current_tokens, a.positions))
        self.assertTrue(
            torch.equal(a.labels, a.positions[:, None] + torch.arange(1, 8)[None, :])
        )
        self.assertTrue(has_trainable_block(mask, 7))
        self.assertFalse(has_trainable_block(torch.tensor([1] * 8), 7))

    def test_objective_uses_full_vocab_l1_and_hard_regen_labels(self):
        draft = torch.randn(2, 7, 13, requires_grad=True)
        teacher = torch.randn_like(draft)
        labels = torch.randint(0, 13, (2, 7))
        numerator, denominator, _ = objective(
            draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=4.0
        )
        ce = torch.nn.functional.cross_entropy(
            draft.flatten(0, 1), labels.flatten(), reduction="none"
        ).reshape(2, 7)
        l1 = (draft.softmax(-1) - teacher.softmax(-1)).abs().sum(-1)
        weights = torch.exp(-torch.arange(7) / 4)[None, :].expand(2, -1)
        torch.testing.assert_close(numerator, ((0.1 * ce + 0.9 * l1) * weights).sum())
        torch.testing.assert_close(denominator, weights.sum())
        (numerator / denominator).backward()
        self.assertTrue(torch.isfinite(draft.grad).all())
        # Without loss_decay_gamma, positions are weighted uniformly.
        numerator, denominator, _ = objective(
            draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=None
        )
        torch.testing.assert_close(numerator, (0.1 * ce + 0.9 * l1).sum())
        torch.testing.assert_close(denominator, torch.tensor(14.0))

    def test_equal_scalar_losses_do_not_hide_missing_position_decay(self):
        # Identical per-position examples have identical scalar means under
        # uniform and decayed weights. Their gradients must still differ.
        torch.manual_seed(17)
        draft = torch.randn(2, 1, 13).repeat(1, 7, 1).requires_grad_()
        teacher = torch.randn(2, 1, 13).repeat(1, 7, 1)
        labels = torch.randint(0, 13, (2, 1)).repeat(1, 7)
        for gamma in (2.0, 4.0):
            with self.subTest(gamma=gamma):
                numerator, denominator, _ = objective(
                    draft, teacher, labels, ce_weight=0.1, l1_weight=0.9, gamma=gamma
                )
                grad = torch.autograd.grad(numerator / denominator, draft)[0]
                relative = grad.abs().sum(dim=(0, 2))
                relative = relative / relative[0]
                expected = torch.exp(-torch.arange(7).float() / gamma)
                torch.testing.assert_close(relative, expected)
                self.assertFalse(torch.allclose(relative, torch.ones(7)))

    def test_yaml_gamma_reaches_effective_training_objective(self):
        for gamma in (2.0, 4.0):
            cfg, registration = configured(gamma)
            self.assertEqual(cfg.deployment.trainer.nnodes, 1)
            self.assertEqual(
                cfg.deployment.trainer.nproc_per_node
                * cfg.training.batch_size
                * cfg.training.accumulation_steps,
                512,
            )
            model = canonical_tiny(cfg)
            self.assertEqual(model.weighting.gamma, gamma)
            self.assertEqual(model.objective.num_anchors, 512)
            with mock.patch(
                "specforge.algorithms.longspark.model.objective", wraps=objective
            ) as loss:
                result = model(features(24), step=0, total_steps=1)
            self.assertEqual(loss.call_args.kwargs["gamma"], gamma)
            self.assertEqual(loss.call_args.args[2].shape[0], 16)
            torch.testing.assert_close(
                result.denominator,
                16 * torch.exp(-torch.arange(7).float() / gamma).sum(),
            )
            result.loss.backward()
            self.assertTrue(
                torch.isfinite(
                    model.draft_model.decoder.markov_head.markov_w1.weight.grad
                ).all()
            )

    def test_tiny_training_backward_freezes_target_and_exports_only_draft(self):
        model = canonical_tiny(configured()[0])
        result = model(features(24), step=0, total_steps=1)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(len(result.terms), 1)
        result.loss.backward()
        for name, value in model.named_parameters():
            if name.startswith("draft_model.decoder."):
                self.assertTrue(value.requires_grad)
                self.assertIsNotNone(value.grad, name)
                self.assertTrue(torch.isfinite(value.grad).all(), name)
            else:
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad, name)
        self.assertTrue(
            all(k.startswith("decoder.") for k in model.draft_model.state_dict())
        )

    def test_draft_weights_materialize_and_export_without_checkpoint_files(self):
        from safetensors.torch import load, save

        cfg = configured()[0]
        draft = canonical_tiny(cfg).draft_model
        weights = load(save(draft.state_dict()))
        restored = canonical_tiny(cfg).draft_model
        restored.load_state_dict(weights, strict=True)
        for key, value in weights.items():
            torch.testing.assert_close(
                restored.state_dict()[key], value, rtol=0, atol=0
            )
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(dict(weights, unexpected=torch.ones(1)))
        weights.pop(next(iter(weights)))
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(weights)

    def test_reference_checkpoint_names_load_into_the_draft(self):
        draft = tiny_model().draft_model
        legacy = {
            "global_memory.queries": (
                "global16_raw256_reference.global_query_generator.learned_query"
            ),
            "state_encoder.": "draft_state_encoder.",
            "block_input.": "parallel_shifted_input.",
            "layers.": "parallel_qwen_layers.",
            "markov_head.": "parallel_markov_head.",
        }
        state = {}
        for key, value in draft.state_dict().items():
            for current, old in legacy.items():
                if key.startswith(current):
                    key = old + key[len(current) :]
                    break
            state[key] = value.clone() + 1
        restored = tiny_model().draft_model
        restored.load_state_dict(state, strict=True)
        for key, value in draft.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value + 1)

    def test_resume_contract_records_the_actual_loss_and_anchor_recipe(self):
        from specforge.algorithms.objectives.registry import objective_record

        a, b = (canonical_tiny(configured(g)[0]) for g in (4.0, 2.0))
        self.assertNotEqual(a.weighting, b.weighting)
        self.assertEqual(
            objective_record("longspark", vars(a.objective))["num_anchors"], 512
        )
        self.assertEqual(
            a.loss_configuration.terms["token"].loss.options,
            {"ce_weight": 0.1, "l1_weight": 0.9},
        )

    def test_evaluation_does_not_add_a_per_batch_collective(self):
        model = canonical_tiny(configured()[0]).eval()
        with mock.patch("torch.distributed.all_reduce") as reduce:
            result = model(features(16), step=0, total_steps=1)
        reduce.assert_not_called()
        self.assertTrue(torch.isfinite(result.loss))

    def test_checkpointed_loss_reduces_partial_final_chunk(self):
        torch.manual_seed(3)
        model = tiny_model()
        states = torch.randn(131, 7, 16, requires_grad=True)
        teacher = torch.randn_like(states)
        previous = torch.randint(0, 48, (131, 7))
        labels = torch.randint(0, 48, (131, 7))
        actual = model.chunked_loss(states, previous, teacher, labels)
        logits = model.draft_model.project_logits(
            states,
            target_final_norm=model.final_norm,
            target_lm_head=model.lm_head,
            previous_token_ids=previous,
        )
        expected = objective(
            logits,
            model.lm_head(teacher),
            labels,
            ce_weight=model.ce_weight,
            l1_weight=model.l1_weight,
            gamma=model.gamma,
        )
        torch.testing.assert_close(actual, expected)
        inputs = (states, model.draft_model.markov_head.markov_w2.weight)
        torch.testing.assert_close(
            torch.autograd.grad(actual[0] / actual[1], inputs),
            torch.autograd.grad(expected[0] / expected[1], inputs),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_global_prefix_scan_matches_general_read(self):
        from specforge.modeling.draft.longspark_context import (
            GlobalMemory,
            TargetContext,
        )

        device = torch.device("cuda")
        torch.manual_seed(0)
        sources, layers, kv_heads, q_heads, length, dim, slots = (
            2,
            2,
            2,
            4,
            140,
            128,
            16,
        )
        keys = torch.randn(sources, layers, kv_heads, length, dim, device=device)
        values = torch.randn(sources, layers, kv_heads, length, dim, device=device)
        lengths = torch.tensor([1, 33, 137, 33, 64, 140], device=device)
        source_indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
        prefix_mask = torch.arange(length, device=device)[None, :] < lengths[:, None]
        upstream = torch.randn(
            lengths.numel(), layers, q_heads, slots, dim, device=device
        )

        gm_opt = GlobalMemory(
            num_layers=layers, num_heads=q_heads, num_slots=slots, head_dim=dim
        ).to(device)
        gm_ref = GlobalMemory(
            num_layers=layers, num_heads=q_heads, num_slots=slots, head_dim=dim
        ).to(device)
        gm_ref.load_state_dict(gm_opt.state_dict())

        ctx_opt = TargetContext(
            global_memory=gm_opt,
            keys=keys,
            values=values,
            prefix_mask=prefix_mask,
            source_indices=source_indices,
            window=32,
        )
        out_opt = ctx_opt.memory.output()
        (out_opt * upstream).sum().backward()

        ctx_ref = TargetContext.__new__(TargetContext)
        ctx_ref.global_memory = gm_ref
        ctx_ref.keys = keys
        ctx_ref.values = values
        ctx_ref.prefix_mask = prefix_mask
        ctx_ref.window = 32
        ctx_ref.source_indices = source_indices
        ctx_ref._cached_rows = ctx_opt._cached_rows
        ctx_ref.global_queries = gm_ref.expand(
            lengths.numel(), device=device, dtype=keys.dtype
        )
        out_ref = ctx_ref._general_read().output()
        (out_ref * upstream).sum().backward()

        torch.testing.assert_close(out_opt, out_ref, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(
            gm_opt.queries.grad, gm_ref.queries.grad, atol=5e-5, rtol=1e-4
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_tiled_recent_window_matches_dense_reference(self):
        from specforge.modeling.draft.longspark_context import (
            _grouped_attention_single_layer,
        )
        from specforge.modeling.draft.longspark_kernels import recent_window_attention

        device = torch.device("cuda")
        torch.manual_seed(1)
        anchors, q_heads, kv_heads, rows, dim, length, window = 6, 8, 2, 7, 128, 96, 32
        query = torch.randn(
            anchors, q_heads, rows, dim, device=device, dtype=torch.bfloat16
        )
        query_ref = query.clone().detach().requires_grad_(True)
        query_opt = query.clone().detach().requires_grad_(True)
        keys = torch.randn(
            2, kv_heads, length, dim, device=device, dtype=torch.bfloat16
        )
        values = torch.randn(
            2, kv_heads, length, dim, device=device, dtype=torch.bfloat16
        )
        source_indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
        prefix_lengths = torch.tensor([1, 17, 32, 33, 64, 96], device=device)

        out_opt, lse_opt = recent_window_attention(
            query=query_opt,
            keys=keys,
            values=values,
            source_indices=source_indices,
            prefix_lengths=prefix_lengths,
            window=window,
            scale=dim**-0.5,
        )
        pos = torch.arange(length, device=device)[None, :]
        win_mask = (pos < prefix_lengths[:, None]) & (
            pos >= (prefix_lengths - window).clamp_min(0)[:, None]
        )
        out_ref, lse_ref = _grouped_attention_single_layer(
            query=query_ref,
            keys=keys[source_indices],
            values=values[source_indices],
            attention_mask=win_mask[:, None, :].expand(-1, rows, -1),
        ).normalized()

        grad_out = torch.randn_like(out_opt)
        grad_lse = torch.randn_like(lse_opt)
        ((out_opt * grad_out).sum() + (lse_opt * grad_lse).sum()).backward()
        ((out_ref * grad_out).sum() + (lse_ref * grad_lse).sum()).backward()

        torch.testing.assert_close(out_opt, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse_opt, lse_ref, atol=2e-2, rtol=2e-2)
        cos = torch.nn.functional.cosine_similarity(
            query_opt.grad.float().flatten(),
            query_ref.grad.float().flatten(),
            dim=0,
        )
        self.assertGreater(cos.item(), 0.999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_chunked_fused_ce_l1_matches_eager_objective(self):
        from specforge.algorithms.longspark.model import objective

        device = torch.device("cuda")
        torch.manual_seed(2)
        model_opt = tiny_model().to(device=device, dtype=torch.bfloat16)
        model_ref = tiny_model().to(device=device, dtype=torch.bfloat16)
        model_ref.load_state_dict(model_opt.state_dict())
        anchors = 10
        block_size = model_opt.draft_model.config.block_size
        hidden = model_opt.draft_model.config.hidden_size
        vocab = model_opt.draft_model.config.vocab_size

        states = torch.randn(
            anchors, block_size, hidden, device=device, dtype=torch.bfloat16
        )
        states_opt = states.clone().detach().requires_grad_(True)
        states_ref = states.clone().detach().requires_grad_(True)
        teacher_hidden = torch.randn(
            anchors, block_size, hidden, device=device, dtype=torch.bfloat16
        )
        previous = torch.randint(0, vocab, (anchors, block_size), device=device)
        labels = torch.randint(0, vocab, (anchors, block_size), device=device)

        num_opt, den_opt, ratios_opt = model_opt.chunked_loss(
            states_opt, previous, teacher_hidden, labels
        )
        (num_opt / den_opt).backward()

        draft_logits = model_ref.draft_model.project_logits(
            states_ref,
            target_final_norm=model_ref.final_norm,
            target_lm_head=model_ref.lm_head,
            previous_token_ids=previous,
        )
        teacher_logits = torch.nn.functional.linear(
            teacher_hidden, model_ref.lm_head.weight
        ).float()
        num_ref, den_ref, ratios_ref = objective(
            draft_logits,
            teacher_logits,
            labels,
            ce_weight=0.1,
            l1_weight=0.9,
            gamma=4.0,
        )
        (num_ref / den_ref).backward()

        torch.testing.assert_close(num_opt, num_ref, atol=1e-3, rtol=1e-4)
        torch.testing.assert_close(den_opt, den_ref)
        torch.testing.assert_close(
            ratios_opt["hard_ce"][0], ratios_ref["hard_ce"][0], atol=1e-3, rtol=1e-4
        )
        torch.testing.assert_close(
            ratios_opt["probability_l1"][0],
            ratios_ref["probability_l1"][0],
            atol=1e-3,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            states_opt.grad, states_ref.grad, atol=1e-3, rtol=1e-2
        )
