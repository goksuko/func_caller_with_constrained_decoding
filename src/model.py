"""Application model boundary around the public LLM SDK API."""

from typing import Protocol

from llm_sdk import Small_LLM_Model


class EncodedInput(Protocol):
    """Tensor-like encoded input returned by the SDK model."""

    def tolist(self) -> list[list[int]]:
        """Return the encoded batch as nested Python lists."""
        ...


class Model(Protocol):
    """Model operations required by application generation."""

    def encode(self, text: str) -> EncodedInput:
        """Encode application text for model inference."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs into text."""
        ...

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return next-token logits for encoded input IDs."""
        ...


class SdkModelAdapter:
    """Adapt the public SDK model API to the application model contract."""

    def __init__(self, model: Small_LLM_Model) -> None:
        """Store the SDK model behind the application boundary."""
        self._model = model

    def encode(self, text: str) -> EncodedInput:
        """Delegate text encoding to the SDK model."""
        return self._model.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        """Delegate token decoding to the SDK model."""
        return self._model.decode(token_ids)

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Delegate next-token scoring to the SDK model."""
        return self._model.get_logits_from_input_ids(input_ids)


def load_model() -> Model:
    """Load the configured SDK model behind the application boundary."""
    try:
        return SdkModelAdapter(
            Small_LLM_Model(trust_remote_code=False)
        )
    except Exception as error:
        raise RuntimeError("Failed to load the LLM model") from error
