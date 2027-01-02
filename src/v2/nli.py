"""Strict NLI scoring protocol, compatibility metadata, and lazy Colab adapter.

This module must remain importable without torch, transformers,
sentence-transformers or src.verification. Model-backed imports happen lazily
inside ColabNliScorer only when scoring.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Protocol, runtime_checkable

from .config import V2Config
from .observations import NliScores


REQUIRED_NLI_LABELS: tuple[str, str, str] = ("contradiction", "entailment", "neutral")
_REQUIRED_LABEL_SET = frozenset(REQUIRED_NLI_LABELS)
_EXPECTED_INDICES = frozenset({0, 1, 2})
_HF_SENTINEL_MAX_LENGTH = 1_000_000


class NliDirection(str, Enum):
    FORWARD = "forward"
    REVERSE = "reverse"


class NliError(RuntimeError):
    """Base error raised by strict NLI scorers."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "nli",
        fallback_used: bool = False,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.fallback_used = bool(fallback_used)


class NliOomError(NliError):
    """Raised when CUDA runs out of memory during NLI inference."""


class NliFallbackError(NliError):
    """Raised when an adapter encounters a synthetic fallback instead of a real score."""

    def __init__(self, message: str, *, stage: str = "fallback") -> None:
        super().__init__(message, stage=stage, fallback_used=True)


class NliOverlengthError(NliError):
    """Raised when tokenized inputs exceed the effective model window without truncating."""


class NliInputError(NliError):
    """Raised when NLI inputs fail preflight validation."""


class NliCompatibilityError(ValueError):
    """Raised when NLI compatibility metadata or label mapping is missing or invalid."""


def _nonempty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NliCompatibilityError(f"{field} must be a non-empty string")
    return value


def _strict_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise NliCompatibilityError(f"{field} must be a boolean")
    return value


def _classify_id2label(raw_label: object) -> str:
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise NliCompatibilityError(f"id2label entry must be a non-empty string, got {raw_label!r}")
    lowered = raw_label.strip().lower()
    matches: list[str] = []
    if "entail" in lowered:
        matches.append("entailment")
    if "neutral" in lowered:
        matches.append("neutral")
    if "contradict" in lowered:
        matches.append("contradiction")
    if len(matches) != 1:
        raise NliCompatibilityError(
            f"id2label entry {raw_label!r} does not map unambiguously to one NLI label"
        )
    return matches[0]


def validate_label_mapping(
    label_mapping: Mapping[str, int] | None,
    id2label: Mapping[int | str, str] | None = None,
) -> tuple[tuple[str, int], ...]:
    """Validate a complete bijective 3-label NLI mapping, optionally against ``id2label``."""

    if not isinstance(label_mapping, Mapping):
        raise NliCompatibilityError("label_mapping must be a mapping of 3 NLI labels to indices")
    if set(label_mapping.keys()) != _REQUIRED_LABEL_SET:
        raise NliCompatibilityError(
            f"label_mapping must have exact keys {REQUIRED_NLI_LABELS}, "
            f"got {tuple(sorted(map(str, label_mapping.keys())))}"
        )

    pairs: list[tuple[str, int]] = []
    seen_indices: set[int] = set()
    for label in REQUIRED_NLI_LABELS:
        idx = label_mapping[label]
        if type(idx) is not int:
            raise NliCompatibilityError(
                f"label_mapping[{label!r}] must be a non-bool int, got {idx!r}"
            )
        if idx not in _EXPECTED_INDICES or idx in seen_indices:
            raise NliCompatibilityError(
                f"label_mapping indices must be a bijection onto (0, 1, 2), got {dict(label_mapping)!r}"
            )
        seen_indices.add(idx)
        pairs.append((label, idx))

    if id2label is not None:
        if not isinstance(id2label, Mapping):
            raise NliCompatibilityError("model config id2label must be a mapping")
        if len(id2label) != 3:
            raise NliCompatibilityError(
                f"model config id2label must have exactly 3 entries, got {len(id2label)}"
            )
        normalized_id2label: dict[int, str] = {}
        for raw_idx, raw_label in id2label.items():
            if type(raw_idx) is bool:
                raise NliCompatibilityError(f"id2label key cannot be a boolean: {raw_idx!r}")
            if isinstance(raw_idx, int):
                idx = raw_idx
            elif isinstance(raw_idx, str) and raw_idx.isdigit():
                idx = int(raw_idx)
            else:
                raise NliCompatibilityError(f"invalid id2label key: {raw_idx!r}")
            if idx not in _EXPECTED_INDICES or idx in normalized_id2label:
                raise NliCompatibilityError(
                    f"id2label keys must be a bijection onto (0, 1, 2), got {dict(id2label)!r}"
                )
            normalized_id2label[idx] = _classify_id2label(raw_label)

        for label, idx in pairs:
            if normalized_id2label.get(idx) != label:
                raise NliCompatibilityError(
                    f"label_mapping ({label}->{idx}) disagrees with id2label "
                    f"({idx}->{normalized_id2label.get(idx)!r})"
                )

    return tuple(sorted(pairs))


@dataclass(frozen=True)
class NliCompatibility:
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    label_mapping: tuple[tuple[str, int], ...]
    add_special_tokens: bool
    max_length: int
    padding: bool
    truncation: bool
    precision: str
    device: str
    runtime: str
    batch_size: int
    pair_retries: int
    sum_tolerance: float

    def __post_init__(self) -> None:
        for field in (
            "model_id",
            "model_revision",
            "tokenizer_id",
            "tokenizer_revision",
            "precision",
            "device",
            "runtime",
        ):
            _nonempty_str(getattr(self, field), f"compatibility.{field}")

        if not isinstance(self.label_mapping, tuple) or len(self.label_mapping) != 3:
            raise NliCompatibilityError(
                "compatibility.label_mapping must be a tuple of 3 (label, index) pairs"
            )
        mapping_dict: dict[str, int] = {}
        for item in self.label_mapping:
            if not isinstance(item, tuple) or len(item) != 2:
                raise NliCompatibilityError(
                    "compatibility.label_mapping entries must be (label, index) tuples"
                )
            label, idx = item
            if not isinstance(label, str) or label in mapping_dict:
                raise NliCompatibilityError(
                    f"compatibility.label_mapping has invalid or duplicate label {label!r}"
                )
            mapping_dict[label] = idx
        canonical = validate_label_mapping(mapping_dict)
        object.__setattr__(self, "label_mapping", canonical)

        _strict_bool(self.add_special_tokens, "compatibility.add_special_tokens")
        _strict_bool(self.padding, "compatibility.padding")
        _strict_bool(self.truncation, "compatibility.truncation")

        if type(self.max_length) is not int or self.max_length < 1:
            raise NliCompatibilityError("compatibility.max_length must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise NliCompatibilityError("compatibility.batch_size must be a positive integer")
        if type(self.pair_retries) is not int or self.pair_retries < 0:
            raise NliCompatibilityError(
                "compatibility.pair_retries must be a non-negative integer"
            )
        if isinstance(self.sum_tolerance, bool) or not isinstance(
            self.sum_tolerance, (int, float)
        ):
            raise NliCompatibilityError("compatibility.sum_tolerance must be a finite number")
        tol = float(self.sum_tolerance)
        if not math.isfinite(tol) or not 0.0 < tol < 1.0:
            raise NliCompatibilityError(
                "compatibility.sum_tolerance must be finite and strictly between 0 and 1"
            )
        object.__setattr__(self, "sum_tolerance", tol)

    def label_index(self) -> dict[str, int]:
        return dict(self.label_mapping)

    def matches_config(self, config: V2Config) -> bool:
        """True when scores recorded under this metadata satisfy the active NLI settings."""
        return (
            self.sum_tolerance == config.nli_sum_tolerance
            and self.batch_size == config.nli_batch_size
            and self.pair_retries == config.nli_pair_retries
            and self.max_length == config.nli_max_length
        )


@runtime_checkable
class NliScorer(Protocol):
    def score(self, premises: list[str], hypotheses: list[str]) -> list[NliScores]:
        ...


def effective_max_length(config_max_length: int, tokenizer: Any, model: Any) -> int:
    """Return the strictest meaningful token-width cap across config, tokenizer and model."""

    if type(config_max_length) is not int or config_max_length < 1:
        raise ValueError("config_max_length must be a positive integer")
    bounds = [config_max_length]
    tok_max = getattr(tokenizer, "model_max_length", None)
    if type(tok_max) is int and 0 < tok_max < _HF_SENTINEL_MAX_LENGTH:
        bounds.append(tok_max)
    model_max = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if type(model_max) is int and model_max > 0:
        bounds.append(model_max)
    return min(bounds)


def validate_nli_scores(scores: object, sum_tolerance: float) -> NliScores:
    """Strictly validate one NLI probability triple without normalizing or rounding."""

    if isinstance(sum_tolerance, bool) or not isinstance(sum_tolerance, (int, float)):
        raise ValueError("sum_tolerance must be a finite number")
    tol = float(sum_tolerance)
    if not math.isfinite(tol) or not 0.0 < tol < 1.0:
        raise ValueError("sum_tolerance must be finite and strictly between 0 and 1")

    if not isinstance(scores, NliScores):
        raise ValueError(f"expected NliScores, got {type(scores).__name__}")

    values: list[float] = []
    for field in ("entailment", "contradiction", "neutral"):
        raw = getattr(scores, field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"NLI {field} must be a finite non-bool number")
        num = float(raw)
        if not math.isfinite(num):
            raise ValueError(f"NLI {field} must be finite")
        if not 0.0 <= num <= 1.0:
            raise ValueError(f"NLI {field} must be in [0, 1], got {num}")
        values.append(num)

    total = math.fsum(values)
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"NLI probabilities sum to {total!r}, outside tolerance {tol!r} of 1.0"
        )
    return scores


def _is_cuda_oom(exc: BaseException, torch_mod: Any) -> bool:
    cuda = getattr(torch_mod, "cuda", None)
    oom_cls = getattr(cuda, "OutOfMemoryError", None)
    if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _preflight_batch(premises: object, hypotheses: object) -> tuple[list[str], list[str]]:
    if (
        isinstance(premises, (str, bytes))
        or not isinstance(premises, Sequence)
        or isinstance(hypotheses, (str, bytes))
        or not isinstance(hypotheses, Sequence)
    ):
        raise NliInputError("premises and hypotheses must be sequences of strings", stage="preflight")
    if len(premises) != len(hypotheses):
        raise NliInputError(
            f"length mismatch: {len(premises)} premises vs {len(hypotheses)} hypotheses",
            stage="preflight",
        )
    if len(premises) == 0:
        raise NliInputError("empty NLI batch", stage="preflight")
    p_list: list[str] = []
    h_list: list[str] = []
    for p, h in zip(premises, hypotheses):
        if not isinstance(p, str) or not p.strip():
            raise NliInputError("premise must be a non-empty string", stage="preflight")
        if not isinstance(h, str) or not h.strip():
            raise NliInputError("hypothesis must be a non-empty string", stage="preflight")
        p_list.append(p)
        h_list.append(h)
    return p_list, h_list


class ColabNliScorer:
    """Strict non-truncating NLI adapter wrapping a V1 ``NLIDetector`` instance or factory.

    Uses ``detector.model``, ``detector.tokenizer``, ``detector.device`` and
    ``detector.label_mapping`` directly. Never calls ``detect()``,
    ``detect_batch()``, ``detect_bidirectional()`` or ``detect_batch_bidirectional()``.
    """

    def __init__(
        self,
        detector: Any | None = None,
        *,
        detector_factory: Callable[[], Any] | None = None,
        config: V2Config,
        compatibility: NliCompatibility,
        torch_module: Any | None = None,
    ) -> None:
        if (detector is None) == (detector_factory is None):
            raise ValueError("supply exactly one of detector or detector_factory")
        if not isinstance(config, V2Config):
            raise ValueError("config must be a V2Config")
        if not isinstance(compatibility, NliCompatibility):
            raise NliCompatibilityError("compatibility must be an NliCompatibility instance")
        if compatibility.truncation is not False:
            raise NliCompatibilityError("ColabNliScorer requires compatibility.truncation=False")
        if compatibility.add_special_tokens is not True:
            raise NliCompatibilityError(
                "ColabNliScorer requires compatibility.add_special_tokens=True"
            )
        if compatibility.padding is not True:
            raise NliCompatibilityError("ColabNliScorer requires compatibility.padding=True")
        if not compatibility.matches_config(config):
            raise NliCompatibilityError(
                "compatibility batch_size, pair_retries, sum_tolerance and max_length "
                "must equal the active NLI configuration"
            )

        self._config = config
        self._compatibility = compatibility
        self._detector_factory = detector_factory
        self._torch_module = torch_module
        self._detector: Any | None = None
        self._label_idx: dict[str, int] | None = None
        self._max_length: int | None = None
        self._model_calls = 0
        self._scored_rows = 0
        self._pair_calls = 0

        if detector is not None:
            self._bind_detector(detector)

    @property
    def compatibility(self) -> NliCompatibility:
        return self._compatibility

    @property
    def model_calls(self) -> int:
        return self._model_calls

    @property
    def scored_rows(self) -> int:
        return self._scored_rows

    @property
    def pair_calls(self) -> int:
        return self._pair_calls

    def _bind_detector(self, detector: Any) -> None:
        model = getattr(detector, "model", None)
        tokenizer = getattr(detector, "tokenizer", None)
        label_mapping = getattr(detector, "label_mapping", None)
        device = getattr(detector, "device", None)
        if model is None or tokenizer is None or device is None:
            raise NliCompatibilityError(
                "detector must expose initialized model, tokenizer, label_mapping and device"
            )
        id2label = getattr(getattr(model, "config", None), "id2label", None)
        if id2label is None:
            raise NliCompatibilityError("detector.model.config.id2label is required")
        canonical = validate_label_mapping(label_mapping, id2label)
        if canonical != self._compatibility.label_mapping:
            raise NliCompatibilityError(
                f"detector label mapping {canonical} does not match compatibility "
                f"{self._compatibility.label_mapping}"
            )
        if hasattr(model, "eval") and callable(model.eval):
            model.eval()
        self._max_length = effective_max_length(self._config.nli_max_length, tokenizer, model)
        if self._max_length != self._compatibility.max_length:
            raise NliCompatibilityError(
                f"detector window {self._max_length} does not match compatibility "
                f"max_length {self._compatibility.max_length}"
            )
        self._label_idx = dict(canonical)
        self._detector = detector

    def _ensure_detector(self) -> Any:
        if self._detector is None:
            assert self._detector_factory is not None
            self._bind_detector(self._detector_factory())
        return self._detector

    def _ensure_torch(self) -> Any:
        if self._torch_module is not None:
            return self._torch_module
        import torch  # noqa: PLC0415 - lazy Colab-only import

        self._torch_module = torch
        return torch

    def score(
        self,
        premises: list[str],
        hypotheses: list[str],
        *,
        max_length: int | None = None,
    ) -> list[NliScores]:
        """Run one strict non-truncating forward batch; never retries or substitutes fallbacks.

        ``max_length`` narrows the window to an active configuration's cap.
        """

        self._pair_calls += 1
        p_list, h_list = _preflight_batch(premises, hypotheses)
        detector = self._ensure_detector()
        torch_mod = self._ensure_torch()
        assert self._label_idx is not None and self._max_length is not None

        tokenizer = detector.tokenizer
        model = detector.model
        device = detector.device

        try:
            inputs = tokenizer(
                p_list,
                h_list,
                add_special_tokens=True,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        except NliError:
            raise
        except Exception as exc:
            raise NliError(f"tokenization failed: {type(exc).__name__}: {exc}", stage="tokenize") from exc

        input_ids = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
        if input_ids is None or not hasattr(input_ids, "shape"):
            raise NliError("tokenizer output is missing input_ids tensor", stage="tokenize")
        shape = tuple(input_ids.shape)
        if len(shape) != 2 or shape[0] != len(p_list):
            raise NliError(
                f"unexpected tokenized input_ids shape {shape} for batch size {len(p_list)}",
                stage="tokenize",
            )
        limit = self._max_length
        if max_length is not None:
            limit = min(limit, effective_max_length(max_length, tokenizer, model))
        if shape[1] > limit:
            raise NliOverlengthError(
                f"tokenized width {shape[1]} exceeds effective max_length {limit}",
                stage="tokenize",
            )

        moved = {k: v.to(device) for k, v in inputs.items()}
        try:
            with torch_mod.no_grad():
                outputs = model(**moved)
                logits = outputs.logits
        except NliError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch_mod):
                cuda = getattr(torch_mod, "cuda", None)
                empty_cache = getattr(cuda, "empty_cache", None)
                if callable(empty_cache):
                    try:
                        empty_cache()
                    except Exception:
                        pass
                raise NliOomError(
                    f"CUDA out of memory during NLI forward: {type(exc).__name__}",
                    stage="forward",
                ) from exc
            raise NliError(
                f"NLI forward failed: {type(exc).__name__}: {exc}",
                stage="forward",
            ) from exc

        self._model_calls += 1
        self._scored_rows += len(p_list)

        logits_shape = tuple(getattr(logits, "shape", ()))
        if logits_shape != (len(p_list), 3):
            raise NliError(
                f"expected logits shape ({len(p_list)}, 3), got {logits_shape}",
                stage="logits",
            )

        try:
            logits_fp32 = logits.float()
            probs_tensor = torch_mod.nn.functional.softmax(logits_fp32, dim=-1)
            rows = probs_tensor.cpu().tolist()
        except Exception as exc:
            raise NliError(
                f"softmax post-processing failed: {type(exc).__name__}: {exc}",
                stage="softmax",
            ) from exc

        if not isinstance(rows, Sequence) or len(rows) != len(p_list):
            raise NliError(
                f"expected {len(p_list)} probability rows, got {len(rows) if isinstance(rows, Sequence) else type(rows).__name__}",
                stage="softmax",
            )

        ent_idx = self._label_idx["entailment"]
        con_idx = self._label_idx["contradiction"]
        neu_idx = self._label_idx["neutral"]
        results: list[NliScores] = []
        for row in rows:
            if not isinstance(row, Sequence) or len(row) != 3:
                raise NliError("softmax row must have exactly 3 probabilities", stage="softmax")
            try:
                results.append(
                    NliScores(
                        entailment=float(row[ent_idx]),
                        contradiction=float(row[con_idx]),
                        neutral=float(row[neu_idx]),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise NliError(f"invalid NLI probability row: {exc}", stage="softmax") from exc
        return results
