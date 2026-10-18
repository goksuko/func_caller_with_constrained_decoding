"""Tests for state-machine constrained decoding."""

import math
from collections.abc import Sequence

import pytest

from src.decoder import (
    ConstrainedDecoder,
    DecoderError,
    DecoderState,
    mask_logits,
)
from src.models import Attribute, FuncDef
from src.token_codec import TokenCodec


class _Tokenizer:
    def __init__(self) -> None:
        self._tokens = {
            "fn_add": 0,
            "fn_other": 1,
            "\n": 2,
            "a": 3,
            "b": 4,
            ",": 5,
            "}": 6,
            "1": 7,
            " text": 8,
        }

    def encode(self, text: str) -> list[int]:
        return [self._tokens[text]]

    def decode(self, token_ids: Sequence[int]) -> str:
        reverse = {value: key for key, value in self._tokens.items()}
        return "".join(reverse[token_id] for token_id in token_ids)

    def vocabulary(self) -> dict[str, int]:
        return dict(self._tokens)


def _function(name: str, parameter: str = "a") -> FuncDef:
    return FuncDef(
        name=name,
        description=name,
        parameters={parameter: Attribute(type="number")},
        returns=Attribute(type="number"),
    )


def test_function_state_allows_only_function_tokens() -> None:
    """The model may rank only tokens that begin a configured function."""
    decoder = ConstrainedDecoder(
        TokenCodec(_Tokenizer()), [_function("fn_add"), _function("fn_other")]
    )

    allowed = decoder.allowed_token_ids(decoder.initial_snapshot())

    assert allowed == frozenset({0, 1})


def test_mask_preserves_allowed_scores_and_rejects_others() -> None:
    """Masking must preserve legal logits and set illegal logits to -inf."""
    masked = mask_logits([1.5, 2.5, 3.5], frozenset({1}))

    assert masked[1] == 2.5
    assert math.isinf(masked[0]) and masked[0] < 0
    assert math.isinf(masked[2]) and masked[2] < 0


def test_function_token_advances_to_terminator_state() -> None:
    """A complete function token must advance before parameters begin."""
    decoder = ConstrainedDecoder(
        TokenCodec(_Tokenizer()), [_function("fn_add")]
    )
    snapshot = decoder.initial_snapshot()

    next_snapshot = decoder.advance(snapshot, 0)

    assert next_snapshot.state == DecoderState.FUNCTION_TERMINATOR
    assert next_snapshot.selected_function is not None


def test_disallowed_token_and_empty_masks_fail_explicitly() -> None:
    """Invalid transitions and empty legal sets must never fall back."""
    decoder = ConstrainedDecoder(
        TokenCodec(_Tokenizer()), [_function("fn_add")]
    )
    with pytest.raises(DecoderError, match="not allowed"):
        decoder.advance(decoder.initial_snapshot(), 2)
    with pytest.raises(DecoderError, match="no allowed"):
        mask_logits([1.0], frozenset())
