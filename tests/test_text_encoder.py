from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from transformers import (
    BertConfig,
    BertModel,
    BertTokenizer,
    GroundingDinoImageProcessor,
    GroundingDinoProcessor,
)

from text_encoder import (
    phrase_delimiter_ids,
    replace_processor_tokenizer,
    swap_text_encoder,
)


def _write_vocab(tmp_path, include_punctuation=True):
    import inspect

    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "onomatopoeia",
        "sound",
        "effect",
    ]
    if include_punctuation:
        tokens.extend([".", "?"])
    tokens.extend(["オノマトペ", "効果音", "##foo"])
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    # transformers 5 renamed BertTokenizer's ``vocab_file`` argument to ``vocab``.
    vocab_kwarg = (
        "vocab"
        if "vocab" in inspect.signature(BertTokenizer.__init__).parameters
        else "vocab_file"
    )
    tokenizer = BertTokenizer(
        **{vocab_kwarg: str(vocab_file)}, do_lower_case=True
    )
    return tokenizer, len(tokens)


class _FakeCore(nn.Module):
    def __init__(self, text_config, with_special_tokens_buffer):
        super().__init__()
        self.config = SimpleNamespace(text_config=text_config)
        self.text_backbone = BertModel(text_config)
        self.text_projection = nn.Linear(text_config.hidden_size, 16)
        if with_special_tokens_buffer:
            self.register_buffer(
                "special_tokens",
                torch.tensor([101, 102, 1012, 1029], dtype=torch.long),
            )


class _FakeGDino(nn.Module):
    def __init__(self, text_config, with_special_tokens_buffer=True):
        super().__init__()
        self.config = SimpleNamespace(text_config=text_config)
        self.model = _FakeCore(text_config, with_special_tokens_buffer)


def _bert_config(hidden_size, vocab_size):
    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=32,
    )


def _save_pretrained_bert(tmp_path, name, config):
    model = BertModel(config)
    path = tmp_path / name
    model.save_pretrained(path)
    return path, model


def test_phrase_delimiter_ids_uses_tokenizer_special_ids(tmp_path):
    tokenizer, _ = _write_vocab(tmp_path)

    ids = phrase_delimiter_ids(tokenizer)

    assert ids == [
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.convert_tokens_to_ids("."),
        tokenizer.convert_tokens_to_ids("?"),
    ]
    assert ids[2] != tokenizer.unk_token_id
    assert ids[3] != tokenizer.unk_token_id


def test_phrase_delimiter_ids_rejects_tokenizer_without_punctuation(tmp_path):
    tokenizer, _ = _write_vocab(tmp_path, include_punctuation=False)

    with pytest.raises(ValueError, match="must contain"):
        phrase_delimiter_ids(tokenizer)


def test_swap_text_encoder_replaces_backbone_and_special_tokens(tmp_path):
    tokenizer, vocab_size = _write_vocab(tmp_path)
    old_config = _bert_config(hidden_size=8, vocab_size=8)
    new_config = _bert_config(hidden_size=8, vocab_size=vocab_size)
    new_path, new_model = _save_pretrained_bert(
        tmp_path, "multilingual-bert", new_config
    )
    model = _FakeGDino(old_config, with_special_tokens_buffer=True)

    returned = swap_text_encoder(model, str(new_path), tokenizer=tokenizer)

    assert returned is model
    assert isinstance(model.model.text_backbone, BertModel)
    assert model.config.text_config.vocab_size == new_config.vocab_size
    assert model.model.config.text_config.vocab_size == new_config.vocab_size
    assert model.model.text_backbone.config.hidden_size == 8
    assert torch.equal(
        model.model.text_backbone.embeddings.word_embeddings.weight,
        new_model.embeddings.word_embeddings.weight,
    )
    assert model.model.special_tokens.tolist() == phrase_delimiter_ids(tokenizer)


def test_swap_text_encoder_updates_legacy_special_tokens(monkeypatch, tmp_path):
    from transformers.models.grounding_dino import modeling_grounding_dino

    monkeypatch.setattr(
        modeling_grounding_dino,
        "SPECIAL_TOKENS",
        [101, 102, 1012, 1029],
    )
    tokenizer, vocab_size = _write_vocab(tmp_path)
    old_config = _bert_config(hidden_size=8, vocab_size=8)
    new_config = _bert_config(hidden_size=8, vocab_size=vocab_size)
    new_path, _ = _save_pretrained_bert(tmp_path, "legacy-bert", new_config)
    model = _FakeGDino(old_config, with_special_tokens_buffer=False)

    swap_text_encoder(model, str(new_path), tokenizer=tokenizer)

    assert modeling_grounding_dino.SPECIAL_TOKENS == phrase_delimiter_ids(tokenizer)


def test_swap_text_encoder_rejects_hidden_size_mismatch(tmp_path):
    tokenizer, vocab_size = _write_vocab(tmp_path)
    old_config = _bert_config(hidden_size=8, vocab_size=8)
    new_config = _bert_config(hidden_size=16, vocab_size=vocab_size)
    new_path, _ = _save_pretrained_bert(tmp_path, "wrong-size-bert", new_config)
    model = _FakeGDino(old_config)

    with pytest.raises(ValueError, match="hidden size mismatch"):
        swap_text_encoder(model, str(new_path), tokenizer=tokenizer)


def test_swap_text_encoder_rejects_vocab_mismatch(tmp_path):
    tokenizer, vocab_size = _write_vocab(tmp_path)
    old_config = _bert_config(hidden_size=8, vocab_size=8)
    new_config = _bert_config(hidden_size=8, vocab_size=vocab_size + 5)
    new_path, _ = _save_pretrained_bert(tmp_path, "wrong-vocab-bert", new_config)
    model = _FakeGDino(old_config)

    with pytest.raises(ValueError, match="vocab size"):
        swap_text_encoder(model, str(new_path), tokenizer=tokenizer)


def test_replace_processor_tokenizer_builds_working_processor(tmp_path):
    tokenizer, _ = _write_vocab(tmp_path)
    image_processor = GroundingDinoImageProcessor()
    base_processor = GroundingDinoProcessor(
        image_processor=image_processor, tokenizer=tokenizer
    )

    new_processor = replace_processor_tokenizer(base_processor, tokenizer)

    assert isinstance(new_processor, GroundingDinoProcessor)
    assert new_processor.tokenizer is tokenizer
    assert new_processor.image_processor is image_processor

    encoded = new_processor(
        images=Image.new("RGB", (32, 24), color=(255, 255, 255)),
        text="onomatopoeia. 効果音",
        return_tensors="pt",
    )
    assert "input_ids" in encoded
    assert "pixel_values" in encoded
    assert encoded["input_ids"].shape[0] == 1
