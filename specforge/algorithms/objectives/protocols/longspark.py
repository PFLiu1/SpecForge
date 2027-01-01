"""Full-vocabulary LongSpark distillation with microbatch normalization."""

from dataclasses import dataclass

from specforge.algorithms.longspark import FEATURES
from specforge.algorithms.longspark.providers import eligible
from ..base import ObjectiveResult, check_options
from ..configuration import LossDefinition
from ..losses import TokenLoss
from ..registry import TrainingRequirements, register_protocol


@register_protocol(
    "longspark",
    architectures=("LongSparkDraftModel",),
    inputs=FEATURES,
    provides=("logits", "teacher_logits", "labels", "chain_positions"),
    trains=("decoder",),
    training=TrainingRequirements(
        capture_method="dspark",
        attention_backends=frozenset({"sdpa", "eager"}),
        reduction="microbatch",
        dataloader_workers=0,
        loss_mask_filter=eligible,
        minimum_loss_tokens=7,
    ),
)
@dataclass
class LongSparkObjective:
    num_anchors: int = 512
    loss_terms = {
        "token": LossDefinition(
            TokenLoss("ce_l1", {"ce_weight": 0.1, "l1_weight": 0.9})
        )
    }

    def __post_init__(self):
        check_options(counts={"num_anchors": self.num_anchors})

    def __call__(self, runtime, batch, **context):
        from specforge.algorithms.longspark.model import LongSparkTrainingModel

        model = runtime.draft_model
        term = runtime.loss_configuration.terms["token"]
        if term.loss.kind != "ce_l1" or runtime.weighting.kind not in (
            "uniform",
            "exponential",
        ):
            raise ValueError(
                "LongSpark requires CE+L1 with uniform or exponential weighting"
            )
        wrapper = LongSparkTrainingModel(
            model.decoder,
            model.embed_tokens,
            model.lm_head,
            runtime.final_norm,
            num_anchors=self.num_anchors,
            gamma=runtime.weighting.gamma,
            ce_weight=term.loss.options.get("ce_weight", 0.1),
            l1_weight=term.loss.options.get("l1_weight", 0.9),
        )
        num, den, ratios = wrapper(**{key: batch[key] for key in FEATURES})
        return ObjectiveResult(
            term.coefficient * num, den, ratios, terms=((term.coefficient, num, den),)
        )
