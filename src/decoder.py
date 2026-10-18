"""State-machine constrained decoding primitives."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from math import inf

from .models import FuncDef
from .token_codec import TokenCodec


class DecoderState(Enum):
    """States used while emitting one function call."""

    FUNCTION_NAME = "function_name"
    FUNCTION_TERMINATOR = "function_terminator"
    PARAMETER_KEY = "parameter_key"
    PARAMETER_VALUE = "parameter_value"
    SEPARATOR = "separator"  # (e.g., comma) is expected between parameters
    OBJECT_TERMINATION = "object_termination"
    COMPLETE = "complete"
    INVALID = "invalid"


class DecoderError(RuntimeError):
    """Raised when a constrained decoding operation cannot continue."""


@dataclass(frozen=True)
class DecoderSnapshot:
    """Immutable decoder state after a token has been consumed."""

    state: DecoderState
    token_ids: tuple[int, ...] = ()
    selected_function: FuncDef | None = None
    parameter_name: str | None = None
    value_text: str = ""


def mask_logits(
    logits: Sequence[float], allowed_token_ids: frozenset[int]
) -> list[float]:
    """Set every disallowed logit to negative infinity."""
    if not allowed_token_ids:
        raise DecoderError("Cannot mask logits with no allowed token IDs")
    if any(
        token_id < 0 or token_id >= len(logits)
        for token_id in allowed_token_ids
    ):
        raise DecoderError("Allowed token ID is outside the logits vocabulary")
    return [
        score if token_id in allowed_token_ids else -inf
        for token_id, score in enumerate(logits)
    ]


# ConstrainedDecoder uses codec-produced token sequences for function and
#  parameter-name prefixes, so the model chooses among legal continuations.
class ConstrainedDecoder:
    """Constrain token selection with a small explicit call grammar.

    Function names and parameter names are matched using token IDs produced by
    ``TokenCodec``. The model still ranks the legal IDs; this class only
    removes IDs that cannot continue the current state.
    """

    def __init__(
        self,
        codec: TokenCodec,
        function_definitions: list[FuncDef],
        vocabulary_size: int | None = None,
    ) -> None:
        """Create a decoder for the supplied functions and vocabulary."""
        self._codec = codec
        self._functions = tuple(function_definitions)
        self._vocabulary_size = vocabulary_size
        if not self._functions:
            raise ValueError("At least one function definition is required")
        if vocabulary_size is not None and vocabulary_size < 1:
            raise ValueError("Vocabulary size must be positive")

    def initial_snapshot(self) -> DecoderSnapshot:
        """Return the initial function-selection state."""
        return DecoderSnapshot(DecoderState.FUNCTION_NAME)

    def value_snapshot(
        self, function: FuncDef, parameter_name: str
    ) -> DecoderSnapshot:
        """Return a parameter-value state for constrained value decoding."""
        if parameter_name not in function.parameters:
            raise DecoderError(
                f"Unknown parameter {parameter_name!r} for {function.name!r}"
            )
        return DecoderSnapshot(
            DecoderState.PARAMETER_VALUE,
            selected_function=function,
            parameter_name=parameter_name,
        )

    def allowed_token_ids(self, snapshot: DecoderSnapshot) -> frozenset[int]:
        """Return token IDs that are legal in the current state."""
        if snapshot.state in {
            DecoderState.COMPLETE,
            DecoderState.INVALID,
        }:
            return frozenset()
        if snapshot.state == DecoderState.FUNCTION_NAME:
            return self._continuations(
                snapshot.token_ids,
                [
                    self._codec.encode(function.name)
                    for function in self._functions
                ],
            )
        if snapshot.state == DecoderState.FUNCTION_TERMINATOR:
            return self._decoded_tokens(lambda text: "\n" in text)
        if snapshot.state == DecoderState.PARAMETER_KEY:
            function = self._require_function(snapshot)
            return self._continuations(
                snapshot.token_ids,
                [self._codec.encode(name) for name in function.parameters],
            )
        if snapshot.state == DecoderState.PARAMETER_VALUE:
            function = self._require_function(snapshot)
            parameter = function.parameters.get(snapshot.parameter_name or "")
            if parameter is None:
                raise DecoderError("Parameter value has no selected parameter")
            if parameter.type == "number":
                return self._decoded_tokens(
                    lambda text: self._is_number_prefix(
                        snapshot.value_text + text.replace("\n", "")
                    )
                    and (
                        bool(text)
                        and (
                            "\n" not in text
                            or self._is_complete_number(
                                snapshot.value_text + text.split("\n", 1)[0]
                            )
                        )
                    )
                )
            return self._decoded_tokens(
                lambda text: bool(text)
                and ("\n" not in text or bool(snapshot.value_text))
            )
        if snapshot.state == DecoderState.SEPARATOR:
            return frozenset({self._one_token(",")})
        if snapshot.state == DecoderState.OBJECT_TERMINATION:
            return frozenset({self._one_token("}")})
        raise DecoderError(f"Unsupported decoder state {snapshot.state!r}")

    # mask_logits preserves allowed scores and assigns negative infinity to
    # disallowed scores.
    def mask_logits(
        self, logits: Sequence[float], snapshot: DecoderSnapshot
    ) -> list[float]:
        """Mask logits according to the current decoder state."""
        return mask_logits(logits, self.allowed_token_ids(snapshot))

    def advance(
        self, snapshot: DecoderSnapshot, token_id: int
    ) -> DecoderSnapshot:
        """Consume one legal token and return the next immutable state."""
        allowed = self.allowed_token_ids(snapshot)
        if token_id not in allowed:
            raise DecoderError(
                f"Token ID {token_id} is not allowed in {snapshot.state.value}"
            )
        token = self._codec.decode([token_id])

        if snapshot.state == DecoderState.FUNCTION_NAME:
            token_ids = snapshot.token_ids + (token_id,)
            function = self._matching_function(token_ids)
            if function is not None:
                return DecoderSnapshot(
                    DecoderState.FUNCTION_TERMINATOR,
                    selected_function=function,
                )
            return replace(snapshot, token_ids=token_ids)
        if snapshot.state == DecoderState.FUNCTION_TERMINATOR:
            return DecoderSnapshot(
                DecoderState.PARAMETER_KEY,
                selected_function=snapshot.selected_function,
            )
        if snapshot.state == DecoderState.PARAMETER_KEY:
            token_ids = snapshot.token_ids + (token_id,)
            function = self._require_function(snapshot)
            parameter_name = self._matching_name(
                token_ids, function.parameters
            )
            if parameter_name is not None:
                return DecoderSnapshot(
                    DecoderState.PARAMETER_VALUE,
                    selected_function=function,
                    parameter_name=parameter_name,
                )
            return replace(snapshot, token_ids=token_ids)
        if snapshot.state == DecoderState.PARAMETER_VALUE:
            if "\n" in token:
                function = self._require_function(snapshot)
                parameter_names = list(function.parameters)
                if snapshot.parameter_name == parameter_names[-1]:
                    next_state = DecoderState.OBJECT_TERMINATION
                else:
                    next_state = DecoderState.SEPARATOR
                value = token.split("\n", 1)[0]
                return replace(
                    snapshot,
                    state=next_state,
                    value_text=snapshot.value_text + value,
                )
            return replace(
                snapshot,
                state=DecoderState.PARAMETER_VALUE,
                value_text=snapshot.value_text + token,
            )
        if snapshot.state == DecoderState.SEPARATOR:
            return replace(snapshot, state=DecoderState.OBJECT_TERMINATION)
        if snapshot.state == DecoderState.OBJECT_TERMINATION:
            return replace(snapshot, state=DecoderState.COMPLETE)
        raise DecoderError(f"Cannot advance from {snapshot.state.value}")

    def _continuations(
        self, prefix: tuple[int, ...], sequences: list[tuple[int, ...]]
    ) -> frozenset[int]:
        """Return the next IDs in sequences that match a token prefix."""
        return frozenset(
            sequence[len(prefix)]
            for sequence in sequences
            if len(sequence) > len(prefix)
            and sequence[: len(prefix)] == prefix
        )

    def _matching_function(self, token_ids: tuple[int, ...]) -> FuncDef | None:
        matches = [
            function
            for function in self._functions
            if self._codec.encode(function.name) == token_ids
        ]
        has_longer_match = any(
            self._codec.encode(function.name)[: len(token_ids)] == token_ids
            and len(self._codec.encode(function.name)) > len(token_ids)
            for function in self._functions
        )
        if matches and not has_longer_match:
            return matches[0]
        return None

    def _matching_name(
        self, token_ids: tuple[int, ...], names: Mapping[str, object]
    ) -> str | None:
        matches = [
            name for name in names if self._codec.encode(name) == token_ids
        ]
        has_longer_match = any(
            self._codec.encode(name)[: len(token_ids)] == token_ids
            and len(self._codec.encode(name)) > len(token_ids)
            for name in names
        )
        if matches and not has_longer_match:
            return matches[0]
        return None

    def _require_function(self, snapshot: DecoderSnapshot) -> FuncDef:
        if snapshot.selected_function is None:
            raise DecoderError("Decoder state has no selected function")
        return snapshot.selected_function

    def _one_token(self, text: str) -> int:
        try:
            return self._codec.token_id(text)
        except ValueError as error:
            raise DecoderError(
                f"Required grammar fragment {text!r} is not one token"
            ) from error

    def _decoded_tokens(
        self, predicate: Callable[[str], bool]
    ) -> frozenset[int]:
        token_ids = frozenset(
            token_id
            for token_id in self._codec.id_to_token
            if predicate(self._codec.decode([token_id]))
        )
        if self._vocabulary_size is not None:
            token_ids = frozenset(
                token_id
                for token_id in token_ids
                if token_id < self._vocabulary_size
            )
        return token_ids

    @staticmethod
    def _is_number_prefix(value: str) -> bool:
        """Return whether text can still become a valid number."""
        if not value or value in {"-", "."}:
            return True
        if any(character not in "-0123456789." for character in value):
            return False
        return (
            value.count("-") <= 1
            and value.count(".") <= 1
            and ("-" not in value[1:])
        )

    @staticmethod
    def _is_complete_number(value: str) -> bool:
        """Return whether a value is a complete numeric literal."""
        if value in {"", "-", ".", "-."}:
            return False
        try:
            float(value)
        except ValueError:
            return False
        return True
