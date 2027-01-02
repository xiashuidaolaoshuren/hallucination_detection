"""Observation assembly, alias projection, strict NLI retries, and claim verification."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ._validation import Span
from .cache import CacheKey, NliCache
from .config import V2Config
from .decisions import V2Decision
from .enums import MeasurementStatus, Mode
from .evidence import Passage, PreparedClaim
from .fusion import decide
from .grounding import compute_grounding
from .identity import resolve_identity
from .incompatibility import find_incompatibility
from .nli import (
    ColabNliScorer,
    NliCompatibility,
    NliCompatibilityError,
    NliDirection,
    NliError,
    NliInputError,
    NliOomError,
    NliOverlengthError,
    NliScorer,
    validate_nli_scores,
)
from .numeric_compare import compare_facts
from .numeric_extract import extract_facts_from_parsed
from .observations import (
    Grounding,
    Identity,
    Incompatibility,
    Measurement,
    MeasurementAttempt,
    NliScores,
    Numeric,
    NumericFact,
    PassageObservation,
)
from .parsing import (
    AliasLink,
    ParsedText,
    parse_text,
    passage_aliases,
    passage_ambiguous_names,
)


def _sanitize_error(stage: str, cause: object, *, batch_size: int | None = None) -> str:
    clean = " ".join(str(cause).split())
    if len(clean) > 240:
        clean = clean[:237] + "..."
    detail = clean or "unknown error"
    if batch_size is not None:
        return f"stage={stage}; batch_size={batch_size}; cause={detail}"
    return f"stage={stage}; cause={detail}"


def _success(value: Any) -> Measurement:
    return Measurement(
        status=MeasurementStatus.SUCCESS,
        value=value,
        attempts=(MeasurementAttempt(MeasurementStatus.SUCCESS),),
        fallback_used=False,
        error=None,
    )


def _failed_once(stage: str, exc: BaseException) -> Measurement:
    message = _sanitize_error(stage, f"{type(exc).__name__}: {exc}")
    return Measurement(
        status=MeasurementStatus.FAILED,
        value=None,
        attempts=(MeasurementAttempt(MeasurementStatus.FAILED, error=message),),
        fallback_used=False,
        error=message,
    )


def _unavailable(reason: str) -> Measurement:
    return Measurement(
        status=MeasurementStatus.UNAVAILABLE,
        value=None,
        attempts=(),
        fallback_used=False,
        error=_sanitize_error("dependency", reason),
    )


def _normalize_subject(subject: str) -> str:
    return " ".join(subject.split()).casefold()


def _is_projectable_subject(subject: str | None) -> bool:
    if subject is None:
        return False
    norm = _normalize_subject(subject)
    return (
        not norm.startswith("metric:")
        and not norm.startswith("fragment:")
        and norm != "distance"
    )


def _project_passage_facts(
    claim_facts: Sequence[NumericFact],
    passage_facts: Sequence[NumericFact],
    aliases: Mapping[str, AliasLink],
    ambiguous_keys: Collection[str] = (),
) -> list[NumericFact]:
    """Keep literal passage facts and add direct one-hop alias copies for bound claim subjects.

    A subject or participant with competing referents in this passage is unbound,
    not dropped. Participant aliases are projected by extraction itself.
    """

    passage_facts = [
        replace(fact, subject=None)
        if (fact.subject is not None and _normalize_subject(fact.subject) in ambiguous_keys)
        or any(
            q.kind == "participant" and _normalize_subject(q.value) in ambiguous_keys
            for q in fact.qualifiers
        )
        else fact
        for fact in passage_facts
    ]
    claim_subjects = {
        _normalize_subject(fact.subject)
        for fact in claim_facts
        if _is_projectable_subject(fact.subject)
    }
    if not claim_subjects or not aliases:
        return list(passage_facts)

    projected = list(passage_facts)
    for fact in passage_facts:
        if not _is_projectable_subject(fact.subject):
            continue
        assert fact.subject is not None
        subj_key = _normalize_subject(fact.subject)
        link = aliases.get(subj_key)
        if link is None:
            continue
        target_key = _normalize_subject(link.other)
        if target_key in claim_subjects and target_key != subj_key:
            projected.append(replace(fact, subject=link.other))
    return projected


class _MemoNlp:
    """Call-local memoizer of successful spaCy docs so parsers share work without cross-call state."""

    def __init__(self, nlp: Any) -> None:
        self._nlp = nlp
        self._docs: dict[str, Any] = {}

    def __call__(self, text: str) -> Any:
        if text in self._docs:
            return self._docs[text]
        doc = self._nlp(text)
        self._docs[text] = doc
        return doc


def _load_spacy_nlp() -> Any:
    import spacy  # noqa: PLC0415 - lazy local import so empty calls stay lightweight

    return spacy.load("en_core_web_sm")


def _unloadable_parser(cause: Exception) -> Any:
    def parse(_text: str) -> Any:
        raise cause

    return parse


def _preflight_inputs(
    claim: object,
    passages: object,
    config: object,
    cache: object,
) -> list[Passage]:
    if not isinstance(claim, PreparedClaim):
        raise ValueError("claim must be a PreparedClaim")
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")
    if cache is not None and not isinstance(cache, NliCache):
        raise ValueError("cache must be an NliCache or None")
    if isinstance(passages, (str, bytes)) or not isinstance(passages, Sequence):
        raise ValueError("passages must be a sequence of Passage")

    items = list(passages)
    by_id: dict[str, Passage] = {}
    versions: set[str] = set()
    for passage in items:
        if not isinstance(passage, Passage):
            raise ValueError("passages must contain only Passage instances")
        if passage.lineage.source_version is None:
            raise ValueError(
                f"Passage {passage.passage_id!r} lineage must record a non-empty source_version"
            )
        versions.add(passage.lineage.source_version)
        previous = by_id.get(passage.passage_id)
        if previous is not None and previous != passage:
            raise ValueError(
                f"Passage ID {passage.passage_id!r} appears with conflicting passage texts or metadata"
            )
        by_id[passage.passage_id] = passage

    if len(versions) > 1:
        raise ValueError(
            "passages mix knowledge-base source_version values: " + ", ".join(sorted(versions))
        )
    return items


@dataclass
class _NliWorkItem:
    indices: list[int]
    premise: str
    hypothesis: str
    cache_keys: list[CacheKey]
    attempts: list[MeasurementAttempt]
    singleton_retries_used: int = 0
    measurement: Measurement[NliScores] | None = None


def _finalize_failed(item: _NliWorkItem) -> None:
    last = item.attempts[-1]
    item.measurement = Measurement(
        status=MeasurementStatus.FAILED,
        value=None,
        attempts=tuple(item.attempts),
        fallback_used=last.fallback_used,
        error=last.error,
    )


def _finalize_success(item: _NliWorkItem, scores: NliScores) -> None:
    item.attempts.append(MeasurementAttempt(MeasurementStatus.SUCCESS))
    status = (
        MeasurementStatus.SUCCESS
        if len(item.attempts) == 1
        else MeasurementStatus.RECOVERED
    )
    item.measurement = Measurement(
        status=status,
        value=scores,
        attempts=tuple(item.attempts),
        fallback_used=False,
        error=None,
    )


def _scores_valid(measurement: Measurement[NliScores], sum_tolerance: float) -> bool:
    try:
        validate_nli_scores(measurement.value, sum_tolerance)
    except ValueError:
        return False
    return True


def _run_nli_direction(
    claim: PreparedClaim,
    passages: list[Passage],
    direction: NliDirection,
    scorer: NliScorer,
    config: V2Config,
    cache: NliCache | None,
) -> list[Measurement[NliScores]]:
    n_passages = len(passages)
    if direction is NliDirection.REVERSE and not config.nli_reverse:
        return [
            Measurement(
                status=MeasurementStatus.UNAVAILABLE,
                value=None,
                attempts=(),
                fallback_used=False,
                error="Reverse NLI disabled by configuration.",
            )
            for _ in passages
        ]

    scorer_compat: NliCompatibility | None = None
    if cache is not None:
        raw_compat = getattr(scorer, "compatibility", None)
        if not isinstance(raw_compat, NliCompatibility):
            raise NliCompatibilityError(
                "scorer must expose an immutable NliCompatibility when cache is provided"
            )
        scorer_compat = raw_compat
        # Scores recorded under other NLI settings are neither reused nor stored.
        if not scorer_compat.matches_config(config):
            cache = None

    results: list[Measurement[NliScores] | None] = [None] * n_passages
    work_items: list[_NliWorkItem] = []
    grouped: dict[tuple[str, str], _NliWorkItem] = {}

    for idx, passage in enumerate(passages):
        if direction is NliDirection.FORWARD:
            premise, hypothesis = passage.text, claim.effective_hypothesis
        else:
            premise, hypothesis = claim.effective_hypothesis, passage.text

        key: CacheKey | None = None
        if cache is not None:
            assert scorer_compat is not None
            key = cache.key_for_pair(claim, passage, direction, compatibility=scorer_compat)
            hit = cache.lookup(key)
            if hit is not None and _scores_valid(hit, config.nli_sum_tolerance):
                results[idx] = hit
                continue
            pair = (premise, hypothesis)
            existing = grouped.get(pair)
            if existing is not None:
                existing.indices.append(idx)
                existing.cache_keys.append(key)
                continue
            item = _NliWorkItem(
                indices=[idx],
                premise=premise,
                hypothesis=hypothesis,
                cache_keys=[key],
                attempts=[],
            )
            grouped[pair] = item
            work_items.append(item)
        else:
            # Keep sibling attempt histories separate when no cache is shared.
            work_items.append(
                _NliWorkItem(
                    indices=[idx],
                    premise=premise,
                    hypothesis=hypothesis,
                    cache_keys=[],
                    attempts=[],
                )
            )

    batch_size = config.nli_batch_size
    retry_budget = config.nli_pair_retries
    queue: deque[list[_NliWorkItem]] = deque(
        work_items[start : start + batch_size]
        for start in range(0, len(work_items), batch_size)
    )

    # The adapter was bound to one window; the active configuration may be narrower.
    window = (
        {"max_length": config.nli_max_length} if isinstance(scorer, ColabNliScorer) else {}
    )

    while queue:
        chunk = queue.popleft()
        size = len(chunk)
        try:
            raw_outputs = scorer.score(
                [item.premise for item in chunk],
                [item.hypothesis for item in chunk],
                **window,
            )
        except (NliOverlengthError, NliInputError) as exc:
            err_msg = _sanitize_error(
                exc.stage,
                f"{type(exc).__name__}: {exc}",
                batch_size=size,
            )
            for item in chunk:
                item.attempts.append(
                    MeasurementAttempt(
                        MeasurementStatus.FAILED,
                        error=err_msg,
                        fallback_used=exc.fallback_used,
                    )
                )
            if size == 1:
                _finalize_failed(chunk[0])
            else:
                # Isolate valid neighbors without retrying known bad/overlength singletons.
                queue.extendleft(reversed([[item] for item in chunk]))
            continue
        except NliOomError as exc:
            err_msg = _sanitize_error(
                exc.stage or "oom",
                f"{type(exc).__name__}: {exc}",
                batch_size=size,
            )
            for item in chunk:
                item.attempts.append(
                    MeasurementAttempt(
                        MeasurementStatus.FAILED,
                        error=err_msg,
                        fallback_used=False,
                    )
                )
            if size > 1:
                mid = size // 2
                halves = [chunk[:mid], chunk[mid:]]
                next_chunks: list[list[_NliWorkItem]] = []
                for half in halves:
                    if len(half) > 1:
                        next_chunks.append(half)
                    else:
                        item = half[0]
                        if item.singleton_retries_used < retry_budget:
                            item.singleton_retries_used += 1
                            next_chunks.append([item])
                        else:
                            _finalize_failed(item)
                if next_chunks:
                    queue.extendleft(reversed(next_chunks))
            else:
                item = chunk[0]
                if item.singleton_retries_used < retry_budget:
                    item.singleton_retries_used += 1
                    queue.appendleft([item])
                else:
                    _finalize_failed(item)
            continue
        except NliCompatibilityError:
            # A lazily bound detector with bad metadata is a setup error, not a retry.
            raise
        except Exception as exc:
            is_nli_err = isinstance(exc, NliError)
            stage = exc.stage if is_nli_err else "score"
            fallback_used = bool(getattr(exc, "fallback_used", False))
            err_msg = _sanitize_error(
                stage,
                f"{type(exc).__name__}: {exc}",
                batch_size=size,
            )
            next_singletons: list[list[_NliWorkItem]] = []
            for item in chunk:
                item.attempts.append(
                    MeasurementAttempt(
                        MeasurementStatus.FAILED,
                        error=err_msg,
                        fallback_used=fallback_used,
                    )
                )
                if item.singleton_retries_used < retry_budget:
                    item.singleton_retries_used += 1
                    next_singletons.append([item])
                else:
                    _finalize_failed(item)
            if next_singletons:
                queue.extendleft(reversed(next_singletons))
            continue

        # Validate returned container cardinality before zipping.
        if (
            isinstance(raw_outputs, (str, bytes))
            or not isinstance(raw_outputs, Sequence)
            or len(raw_outputs) != size
        ):
            actual = (
                len(raw_outputs)
                if isinstance(raw_outputs, Sequence) and not isinstance(raw_outputs, (str, bytes))
                else type(raw_outputs).__name__
            )
            err_msg = _sanitize_error(
                "validate_batch",
                f"expected {size} NLI score(s), got {actual}",
                batch_size=size,
            )
            next_singletons = []
            for item in chunk:
                item.attempts.append(
                    MeasurementAttempt(MeasurementStatus.FAILED, error=err_msg)
                )
                if item.singleton_retries_used < retry_budget:
                    item.singleton_retries_used += 1
                    next_singletons.append([item])
                else:
                    _finalize_failed(item)
            if next_singletons:
                queue.extendleft(reversed(next_singletons))
            continue

        # Validate each row individually; never retry invalid returned data.
        for item, raw_score in zip(chunk, raw_outputs):
            try:
                validated = validate_nli_scores(raw_score, config.nli_sum_tolerance)
            except ValueError as exc:
                err_msg = _sanitize_error("validate_row", str(exc), batch_size=size)
                item.attempts.append(
                    MeasurementAttempt(MeasurementStatus.FAILED, error=err_msg)
                )
                _finalize_failed(item)
                continue
            _finalize_success(item, validated)

    for item in work_items:
        assert item.measurement is not None
        if cache is not None and item.measurement.status in (
            MeasurementStatus.SUCCESS,
            MeasurementStatus.RECOVERED,
        ):
            for key in item.cache_keys:
                cache.store(key, item.measurement)
        for idx in item.indices:
            results[idx] = item.measurement

    return [measurement for measurement in results if measurement is not None]


def build_observations(
    claim: PreparedClaim,
    passages: Sequence[Passage],
    scorer: NliScorer,
    config: V2Config,
    cache: NliCache | None = None,
    *,
    nlp: Any | None = None,
) -> list[PassageObservation]:
    """Run all HD-V2-001 measurements per claim–passage pair without silent fallbacks."""

    requested = _preflight_inputs(claim, passages, config, cache)
    if not requested:
        return []
    # A repeated passage is measured once (preflight guarantees equal copies).
    passage_list = list({p.passage_id: p for p in requested}.values())

    raw_nlp = nlp
    if raw_nlp is None:
        try:
            raw_nlp = _load_spacy_nlp()
        except Exception as exc:
            # Surface the load failure through the per-passage parse envelope.
            raw_nlp = _unloadable_parser(exc)
    memo_nlp = _MemoNlp(raw_nlp)

    # Run independent NLI measurements first for every passage pair.
    nli_forward = _run_nli_direction(
        claim, passage_list, NliDirection.FORWARD, scorer, config, cache
    )
    nli_reverse = _run_nli_direction(
        claim, passage_list, NliDirection.REVERSE, scorer, config, cache
    )

    # Parse and extract numeric facts from claim.original_text once per invocation.
    claim_parsed: ParsedText | None = None
    claim_parse_exc: BaseException | None = None
    claim_parse_error: str | None = None
    try:
        claim_parsed = parse_text(claim.original_text, memo_nlp, config)
    except Exception as exc:
        claim_parse_exc = exc
        claim_parse_error = _sanitize_error("parse_claim", f"{type(exc).__name__}: {exc}")

    claim_facts: list[NumericFact] | None = None
    claim_extract_exc: BaseException | None = None
    if claim_parsed is not None:
        try:
            claim_facts = extract_facts_from_parsed(
                claim_parsed, config, alias_participants=False
            )
        except Exception as exc:
            claim_extract_exc = exc

    observations: list[PassageObservation] = []
    for idx, passage in enumerate(passage_list):
        passage_parsed: ParsedText | None = None
        passage_parse_exc: BaseException | None = None
        passage_parse_error: str | None = None

        if claim_parsed is not None:
            try:
                passage_parsed = parse_text(passage.text, memo_nlp, config)
            except Exception as exc:
                passage_parse_exc = exc
                passage_parse_error = _sanitize_error(
                    "parse_passage", f"{type(exc).__name__}: {exc}"
                )

        # Identity (uses original_text only)
        identity_m: Measurement[Identity]
        if claim_parse_exc is not None:
            identity_m = _failed_once("identity.parse_claim", claim_parse_exc)
        elif passage_parse_exc is not None:
            identity_m = _failed_once("identity.parse_passage", passage_parse_exc)
        else:
            try:
                identity_val = resolve_identity(
                    claim.original_text, passage.text, memo_nlp, config
                )
                identity_m = _success(identity_val)
            except Exception as exc:
                identity_m = _failed_once("identity.resolve", exc)

        # Numeric extraction (with passage-local one-hop alias projection) & comparison
        numeric_m: Measurement[Numeric]
        if claim_parse_error is not None:
            numeric_m = _unavailable(f"claim parse failed ({claim_parse_error})")
        elif claim_extract_exc is not None:
            numeric_m = _failed_once("numeric.extract_claim", claim_extract_exc)
        elif passage_parse_error is not None:
            numeric_m = _unavailable(f"passage parse failed ({passage_parse_error})")
        else:
            assert claim_parsed is not None and claim_facts is not None and passage_parsed is not None
            try:
                raw_passage_facts = extract_facts_from_parsed(passage_parsed, config)
                aliases = passage_aliases(passage_parsed)
                projected_facts = _project_passage_facts(
                    claim_facts,
                    raw_passage_facts,
                    aliases,
                    passage_ambiguous_names(passage_parsed),
                )
            except Exception as exc:
                numeric_m = _failed_once("numeric.extract_passage", exc)
            else:
                try:
                    numeric_val = compare_facts(claim_facts, projected_facts, config)
                    numeric_m = _success(numeric_val)
                except Exception as exc:
                    numeric_m = _failed_once("numeric.compare", exc)

        # Grounding (depends on identity AND numeric; uses original_text only)
        grounding_m: Measurement[Grounding]
        if identity_m.value is None:
            grounding_m = _unavailable("identity measurement unavailable")
        elif numeric_m.value is None:
            grounding_m = _unavailable("numeric measurement unavailable")
        else:
            try:
                grounding_val = compute_grounding(
                    claim.original_text,
                    passage.text,
                    identity_m.value,
                    numeric_m.value,
                    config,
                )
                grounding_m = _success(grounding_val)
            except Exception as exc:
                grounding_m = _failed_once("grounding.compute", exc)

        # Incompatibility (depends on both parses AND numeric; independent of grounding & NLI)
        incompat_m: Measurement[Incompatibility]
        if claim_parsed is None or passage_parsed is None:
            incompat_m = _unavailable("parsed claim or passage unavailable")
        elif numeric_m.value is None:
            incompat_m = _unavailable("numeric measurement unavailable")
        else:
            try:
                incompat_val = find_incompatibility(
                    claim.original_text,
                    passage.text,
                    (claim_parsed, passage_parsed),
                    numeric_m.value,
                    config,
                )
                incompat_m = _success(incompat_val)
            except Exception as exc:
                incompat_m = _failed_once("incompatibility.find", exc)

        observations.append(
            PassageObservation(
                claim=claim,
                passage=passage,
                nli_forward=nli_forward[idx],
                nli_reverse=nli_reverse[idx],
                grounding=grounding_m,
                identity=identity_m,
                numeric=numeric_m,
                incompatibility=incompat_m,
            )
        )

    by_id = {o.passage_id: o for o in observations}
    return [by_id[p.passage_id] for p in requested]


def verify_claim(
    claim: PreparedClaim,
    passages: Sequence[Passage],
    scorer: NliScorer,
    config: V2Config,
    cache: NliCache | None = None,
    *,
    nlp: Any | None = None,
) -> tuple[list[PassageObservation], V2Decision, V2Decision]:
    """Assemble observations once and emit both Coherent and Independent Control decisions."""

    observations = build_observations(
        claim, passages, scorer, config, cache=cache, nlp=nlp
    )
    coherent = decide(claim, observations, config, Mode.COHERENT)
    control = decide(claim, observations, config, Mode.INDEPENDENT_CONTROL)
    return observations, coherent, control
