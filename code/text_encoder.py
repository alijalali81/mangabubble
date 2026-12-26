"""Helpers for replacing Grounding DINO's English-only text encoder.

Grounding DINO ships with a ``bert-base-uncased`` text backbone and tokenizer.
That encoder is English-only, so Japanese prompts and labels are poorly
tokenized and carry no Japanese semantics.  This module swaps the backbone for
a multilingual BERT model of the same hidden size and rebuilds the processor
with the matching tokenizer.

Transformer note: the phrase delimiters (``[CLS]``, ``[SEP]``, ``.``, ``?``)
are tokenizer-specific.  Newer ``transformers`` versions store them in a
``special_tokens`` buffer on ``GroundingDinoModel``; older versions read a
module-level ``SPECIAL_TOKENS`` constant.  Both representations are updated.
"""

from __future__ import annotations

import torch
from transformers import (
    AutoTokenizer,
    BertModel,
    GroundingDinoProcessor,
)

DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-base"
DEFAULT_TEXT_ENCODER = "bert-base-multilingual-cased"


def _grounding_dino_core(model):
    """Return the ``GroundingDinoModel`` that owns the text backbone."""
    core = getattr(model, "model", None)
    if core is not None and hasattr(core, "text_backbone"):
        return core
    if hasattr(model, "text_backbone"):
        return model
    raise TypeError(
        "Expected a Grounding DINO model or wrapper with a text_backbone."
    )


def phrase_delimiter_ids(tokenizer) -> list[int]:
    """Return the token ids that split prompt phrases for ``tokenizer``."""
    period_id = tokenizer.convert_tokens_to_ids(".")
    question_id = tokenizer.convert_tokens_to_ids("?")
    unknown_id = tokenizer.unk_token_id
    if period_id in (None, unknown_id) or question_id in (None, unknown_id):
        raise ValueError(
            "Text encoder tokenizer must contain '.' and '?' as standalone "
            "tokens so Grounding DINO can split prompt phrases."
        )
    return [
        int(tokenizer.cls_token_id),
        int(tokenizer.sep_token_id),
        int(period_id),
        int(question_id),
    ]


def _configure_phrase_delimiters(core, tokenizer) -> list[int]:
    delimiter_ids = phrase_delimiter_ids(tokenizer)

    if hasattr(core, "special_tokens"):
        # transformers >= 5: persistent buffer, saved with the model weights.
        existing = core.special_tokens
        core.special_tokens = torch.tensor(
            delimiter_ids, dtype=existing.dtype, device=existing.device
        )
    else:
        # transformers 4.x: module-level constant used by the forward pass.
        import transformers.models.grounding_dino.modeling_grounding_dino as gdino_modeling

        gdino_modeling.SPECIAL_TOKENS = list(delimiter_ids)

    return delimiter_ids


def swap_text_encoder(
    model,
    text_encoder_id: str = DEFAULT_TEXT_ENCODER,
    tokenizer=None,
):
    """Replace a Grounding DINO model's text backbone in place.

    The new encoder must be a BERT-compatible model whose hidden size matches
    the original text configuration (768 for Grounding DINO base/tiny), since
    the text projection and text enhancer are kept.  The new encoder is loaded
    with its full pretrained weights; adapters (e.g. LoRA) can be wrapped
    afterwards.

    Args:
        model: ``GroundingDinoForObjectDetection`` or ``GroundingDinoModel``.
        text_encoder_id: Hugging Face model id/path for the new BERT encoder.
        tokenizer: Optional tokenizer matching ``text_encoder_id``.

    Returns:
        The modified model.
    """
    core = _grounding_dino_core(model)
    text_config = getattr(model.config, "text_config", None)
    if text_config is None:
        text_config = getattr(core.config, "text_config", None)
    if text_config is None:
        raise ValueError("Grounding DINO config has no text_config to replace.")

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(text_encoder_id)

    new_backbone = BertModel.from_pretrained(
        text_encoder_id, add_pooling_layer=False
    )
    new_config = new_backbone.config

    if new_config.hidden_size != text_config.hidden_size:
        raise ValueError(
            f"Text encoder hidden size mismatch: expected "
            f"{text_config.hidden_size}, got {new_config.hidden_size} from "
            f"{text_encoder_id!r}."
        )
    if hasattr(core, "text_projection"):
        projection_in = core.text_projection.in_features
        if projection_in != new_config.hidden_size:
            raise ValueError(
                f"text_projection expects {projection_in} features, but "
                f"{text_encoder_id!r} produces {new_config.hidden_size}."
            )
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is not None and vocab_size != new_config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab size ({vocab_size}) does not match text encoder "
            f"vocab size ({new_config.vocab_size})."
        )

    old_backbone = core.text_backbone
    try:
        old_param = next(old_backbone.parameters())
        old_device, old_dtype = old_param.device, old_param.dtype
    except StopIteration:  # pragma: no cover - defensive for empty stubs
        old_device, old_dtype = torch.device("cpu"), torch.float32

    core.text_backbone = new_backbone.to(device=old_device, dtype=old_dtype)

    if hasattr(model, "config"):
        model.config.text_config = new_config
    if hasattr(core, "config"):
        core.config.text_config = new_config

    _configure_phrase_delimiters(core, tokenizer)
    return model


def replace_processor_tokenizer(processor, tokenizer) -> GroundingDinoProcessor:
    """Return a Grounding DINO processor using ``tokenizer`` for text."""
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise TypeError("processor must expose an image_processor.")
    return GroundingDinoProcessor(
        image_processor=image_processor, tokenizer=tokenizer
    )


def load_multilingual_gdino(
    model_id: str = DEFAULT_MODEL_ID,
    text_encoder_id: str = DEFAULT_TEXT_ENCODER,
    device: str | None = None,
):
    """Load Grounding DINO with a multilingual text encoder and processor."""
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(text_encoder_id)
    processor = replace_processor_tokenizer(processor, tokenizer)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    swap_text_encoder(model, text_encoder_id=text_encoder_id, tokenizer=tokenizer)

    if device is not None:
        model = model.to(device)
    return model, processor
