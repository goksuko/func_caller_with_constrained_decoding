"""Characterization tests for constrained generation."""

from collections.abc import Sequence

import pytest

from src.generators import (
    _predict_token_candidates,
    from_prompt_to_func,
    from_prompt_to_params,
)
from src.models import Attribute, FuncDef, PromptInput
from src.token_codec import TokenCodec


class _EncodedInput:
    """Provide the tensor-like interface used by the current generator."""

    def __init__(self, token_ids: list[int]) -> None:
        self._token_ids = token_ids

    def tolist(self) -> list[list[int]]:
        return [self._token_ids]


class _FakeModel:
    """Return deterministic token text and logits without loading a model."""

    def __init__(
        self,
        token_texts: dict[int, str],
        logits: Sequence[float],
    ) -> None:
        self._token_texts = token_texts
        self._logits = list(logits)
        self.encoded_texts: list[str] = []

    def encode(self, text: str) -> _EncodedInput:
        self.encoded_texts.append(text)
        return _EncodedInput([])

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._token_texts[token_ids[0]]

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        return self._logits

    def get_path_to_vocab_file(self) -> str:
        raise NotImplementedError("The fake model has no vocabulary file.")


class _SequenceModel(_FakeModel):
    """Return one predetermined logits vector for each prediction step."""

    def __init__(
        self,
        token_texts: dict[int, str],
        logits_by_step: Sequence[Sequence[float]],
    ) -> None:
        super().__init__(token_texts, logits_by_step[0])
        self._logits_by_step = [list(logits) for logits in logits_by_step]
        self._step = 0

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        logits = self._logits_by_step[self._step]
        self._step += 1
        return logits


class _ModelTokenizer:
    """Adapt a fake model to the codec contract for generator tests."""

    def __init__(self, model: _FakeModel) -> None:
        self._model = model

    def encode(self, text: str) -> list[int]:
        for token_id, token in self._model._token_texts.items():
            if token.lstrip() == text:
                return [token_id]
        return []

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._model.decode(list(token_ids))

    def vocabulary(self) -> dict[str, int]:
        return {
            f"token_{token_id}": token_id
            for token_id in self._model._token_texts
        }


def _codec(model: _FakeModel) -> TokenCodec:
    return TokenCodec(_ModelTokenizer(model))


def _function(
    name: str,
    parameter_name: str,
    parameter_type: str,
) -> FuncDef:
    return FuncDef(
        name=name,
        description=f"{name} function",
        parameters={parameter_name: Attribute(type=parameter_type)},
        returns=Attribute(type="string"),
    )


def test_predict_candidates_preserves_model_ranking() -> None:
    """Return ranked candidates without function-name heuristics."""
    model = _FakeModel(
        {
            0: " unrelated",
            1: " add",
            2: "ad",
            3: "d",
            4: "",
        },
        [5, 4, 3, 2, 1],
    )
    codec = _codec(model)

    candidates = _predict_token_candidates(
        model,
        codec,
        "prompt",
        "",
    )

    assert candidates == [" unrelated", " add", "ad", "d", ""]


def test_predict_candidates_deduplicates_decoded_text() -> None:
    """Do not return duplicate text when multiple IDs decode identically."""
    model = _FakeModel(
        {0: "same", 1: "same", 2: "other", 3: ""},
        [4, 3, 2, 1],
    )
    codec = _codec(model)

    candidates = _predict_token_candidates(model, codec, "prompt", "")

    assert candidates == ["same", "other", ""]


def test_from_prompt_to_func_returns_matching_name() -> None:
    """Accept the exact function name produced by the model."""
    model = _SequenceModel(
        {0: " add", 1: "\n"},
        [[2, 1], [1, 2]],
    )
    prompt = PromptInput(prompt="add two numbers")
    codec = _codec(model)

    result = from_prompt_to_func(
        model,
        codec,
        prompt,
        [_function("add", "a", "number")],
    )

    assert result == "add"


def test_from_prompt_to_func_masks_unknown_top_token() -> None:
    """Mask unknown tokens while preserving legal model ranking."""
    model = _SequenceModel(
        {0: " unrelated", 1: " add", 2: "\n"},
        [[3, 2, 1], [2, 1, 3]],
    )
    prompt = PromptInput(prompt="add two numbers")
    codec = _codec(model)

    result = from_prompt_to_func(
        model,
        codec,
        prompt,
        [_function("add", "a", "number")],
    )

    assert result == "add"


def test_string_parameter_stops_at_newline() -> None:
    """Return a string parameter when the model emits a newline terminator."""
    model = _SequenceModel(
        {0: "hello", 1: "\n"},
        [[2, 1], [1, 2]],
    )
    codec = _codec(model)
    prompt = PromptInput(prompt="say hello")

    result = from_prompt_to_params(
        model,
        codec,
        prompt,
        _function("greet", "message", "string"),
    )

    assert result == {"message": "hello"}


def test_number_parameter_stops_at_newline() -> None:
    """Convert a numeric prefix to a float at a newline terminator."""
    model = _SequenceModel(
        {0: "12", 1: "\n"},
        [[2, 1], [1, 2]],
    )
    codec = _codec(model)
    prompt = PromptInput(prompt="use twelve")

    result = from_prompt_to_params(
        model,
        codec,
        prompt,
        _function("count", "amount", "number"),
    )

    assert result == {"amount": 12.0}


def test_number_parameter_rejects_invalid_prefix() -> None:
    """Raise when no proposed token can extend a valid number."""
    model = _FakeModel({0: "not-a-number"}, [1])
    codec = _codec(model)
    prompt = PromptInput(prompt="use text as a number")

    with pytest.raises(RuntimeError, match="no allowed token IDs"):
        from_prompt_to_params(
            model,
            codec,
            prompt,
            _function("count", "amount", "number"),
        )
