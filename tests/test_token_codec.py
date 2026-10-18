"""Tests for the application token codec."""

from collections.abc import Sequence

import pytest

from src.token_codec import TokenCodec


class _FakeTokenizer:
    """Provide deterministic tokenization without loading a model."""

    def __init__(self, encoded: dict[str, list[int]]) -> None:
        self.encoded = encoded
        self.encode_calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.encode_calls.append(text)
        return self.encoded[text]

    def decode(self, token_ids: Sequence[int]) -> str:
        return "|".join(str(token_id) for token_id in token_ids)

    def vocabulary(self) -> dict[str, int]:
        return {"hello": 1, "world": 2}


def test_codec_round_trips_through_tokenizer() -> None:
    """Delegate encoding and decoding to the backing tokenizer."""
    tokenizer = _FakeTokenizer({"hello world": [1, 2]})
    codec = TokenCodec(tokenizer)

    token_ids = codec.encode("hello world")

    assert token_ids == (1, 2)
    assert codec.decode(token_ids) == "1|2"


def test_codec_caches_encoded_text() -> None:
    """Encode the same text through the tokenizer only once."""
    tokenizer = _FakeTokenizer({"hello": [1]})
    codec = TokenCodec(tokenizer)

    assert codec.encode("hello") == (1,)
    assert codec.encode("hello") == (1,)

    assert tokenizer.encode_calls == ["hello"]


def test_token_id_requires_exactly_one_token() -> None:
    """Reject text that encodes to zero or multiple tokens."""
    tokenizer = _FakeTokenizer({"hello": [1], "hello world": [1, 2]})
    codec = TokenCodec(tokenizer)

    assert codec.token_id("hello") == 1
    with pytest.raises(ValueError, match="Expected one token"):
        codec.token_id("hello world")


def test_codec_exposes_both_read_only_vocabulary_mappings() -> None:
    """Expose token and ID lookup without allowing mutation."""
    codec = TokenCodec(_FakeTokenizer({}))

    assert codec.token_to_id == {"hello": 1, "world": 2}
    assert codec.id_to_token == {1: "hello", 2: "world"}
    with pytest.raises(TypeError):
        codec.token_to_id["new"] = 3  # type: ignore[index]


def test_codec_rejects_duplicate_token_ids() -> None:
    """Reject ambiguous reverse vocabulary mappings."""
    class DuplicateVocabularyTokenizer(_FakeTokenizer):
        def vocabulary(self) -> dict[str, int]:
            return {"hello": 1, "hi": 1}

    with pytest.raises(ValueError, match="multiple tokens"):
        TokenCodec(DuplicateVocabularyTokenizer({}))
