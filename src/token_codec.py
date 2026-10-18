"""Stable application-facing tokenization and vocabulary access."""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from types import MappingProxyType
from typing import Protocol


class Tokenizer(Protocol):
    """Tokenizer operations required by the application codec."""

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs into text."""
        ...

    def vocabulary(self) -> Mapping[str, int]:
        """Return the tokenizer vocabulary."""
        ...


class TokenCodec:
    """Provide cached tokenization and safe vocabulary lookup."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        """Create a codec backed by a concrete tokenizer."""
        vocabulary = dict(tokenizer.vocabulary())
        id_to_token: dict[int, str] = {}
        for token, token_id in vocabulary.items():
            if token_id in id_to_token:
                raise ValueError(
                    f"Vocabulary maps multiple tokens to ID {token_id}"
                )
            id_to_token[token_id] = token

        self._tokenizer = tokenizer
        self._token_to_id = MappingProxyType(vocabulary)
        self._id_to_token = MappingProxyType(id_to_token)

    @lru_cache(maxsize=None)
    def encode(self, text: str) -> tuple[int, ...]:
        """Encode text and cache the immutable token-ID sequence."""
        return tuple(self._tokenizer.encode(text))

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs using the backing tokenizer."""
        return self._tokenizer.decode(token_ids)

    def token_id(self, text: str) -> int:
        """Return one token ID or raise if text is not one token."""
        token_ids = self.encode(text)
        if len(token_ids) != 1:
            raise ValueError(
                f"Expected one token for {text!r}, got {token_ids}"
            )
        return token_ids[0]

    @property
    def token_to_id(self) -> Mapping[str, int]:
        """Return a read-only token-to-ID vocabulary mapping."""
        return self._token_to_id

    @property
    def id_to_token(self) -> Mapping[int, str]:
        """Return a read-only ID-to-token vocabulary mapping."""
        return self._id_to_token
