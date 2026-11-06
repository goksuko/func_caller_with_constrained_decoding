"""Tests for per-prompt LLM error handling."""

from collections.abc import Sequence

from src.llm import _model_on_job
from src.models import Attribute, FuncDef, PromptInput
from src.token_codec import TokenCodec


class _EncodedInput:
    """Provide the tensor-like interface expected by generation."""

    def tolist(self) -> list[list[int]]:
        """Return an empty encoded input."""
        return [[]]


class _UnknownFunctionModel:
    """Produce an unknown function name and a newline terminator."""

    def encode(self, text: str) -> _EncodedInput:
        """Return a fake encoded prompt."""
        return _EncodedInput()

    def decode(self, token_ids: Sequence[int]) -> str:
        """Return text that cannot be a configured function name."""
        return "unknown function\n"

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return one deterministic token candidate."""
        return [1.0]

    def get_path_to_vocab_file(self) -> str:
        """Report that this fake model has no vocabulary file."""
        raise NotImplementedError("The fake model has no vocabulary file.")


class _Tokenizer:
    """Provide codec behavior for the fake model."""

    def encode(self, text: str) -> list[int]:
        return []

    def decode(self, token_ids: Sequence[int]) -> str:
        return "unknown function\n"

    def vocabulary(self) -> dict[str, int]:
        return {"unknown": 0}


def test_model_on_job_catches_function_selection_runtime_error() -> None:
    """Return a failed result instead of aborting the application run."""
    function = FuncDef(
        name="fn_add",
        description="Add numbers.",
        parameters={"a": Attribute(type="number")},
        returns=Attribute(type="number"),
    )
    model = _UnknownFunctionModel()
    result = _model_on_job(
        model,
        TokenCodec(_Tokenizer()),
        PromptInput(prompt="add two numbers"),
        [function],
    )

    assert result == {}
