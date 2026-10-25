"""Application model boundary around the public LLM SDK API."""

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from llm_sdk import Small_LLM_Model

from .token_codec import TokenCodec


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

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs into text."""
        ...

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return next-token logits for encoded input IDs."""
        ...

    def get_path_to_vocab_file(self) -> str:
        """Return the public SDK path to the model vocabulary file."""
        ...


class SdkModelAdapter:
    """Adapt the public SDK model API to the application model contract."""

    def __init__(self, model: Small_LLM_Model) -> None:
        """Store the SDK model behind the application boundary."""
        self._model = model

    def encode(self, text: str) -> EncodedInput:
        """Delegate text encoding to the SDK model."""
        return self._model.encode(text)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Delegate token decoding to the SDK model."""
        return self._model.decode(list(token_ids))

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Delegate next-token scoring to the SDK model."""
        return self._model.get_logits_from_input_ids(input_ids)

    def get_path_to_vocab_file(self) -> str:
        """Delegate vocabulary-file lookup to the SDK model."""
        return self._model.get_path_to_vocab_file()


class SdkTokenizerAdapter:
    """Adapt public SDK model methods to the application tokenizer contract."""

    def __init__(self, model: Model) -> None:
        """Store the model used for tokenization and vocabulary access."""
        self._model = model

    def encode(self, text: str) -> list[int]:
        """Encode text through the SDK model."""
        encoded = self._model.encode(text).tolist()
        if len(encoded) != 1:
            raise RuntimeError("The SDK returned an invalid encoded batch")
        return encoded[0]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs through the SDK model."""
        return self._model.decode(list(token_ids))

    def vocabulary(self) -> dict[str, int]:
        """Load the vocabulary through the SDK's public file accessor."""
        vocabulary_path = Path(self._model.get_path_to_vocab_file())
        with vocabulary_path.open(encoding="utf-8") as vocabulary_file:
            vocabulary = json.load(vocabulary_file)
        if not isinstance(vocabulary, dict):
            raise ValueError("The model vocabulary must be a JSON object")
        return vocabulary


def create_codec(model: Model) -> TokenCodec:
    """Create a codec backed by the supplied application model."""
    return TokenCodec(SdkTokenizerAdapter(model))


@lru_cache(maxsize=1)
def load_model() -> Model:
    """Load the configured SDK model behind the application boundary."""
    try:
        return SdkModelAdapter(
            Small_LLM_Model(trust_remote_code=False)
        )
    except Exception as error:
        raise RuntimeError("Failed to load the LLM model") from error
