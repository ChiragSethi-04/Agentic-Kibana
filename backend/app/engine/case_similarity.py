"""Embedding-based case similarity cache (cost-optimisation layer).

Sits between ``cost_gate`` and the router/investigator in the pipeline.  When a
new ``Cluster`` closely resembles a recently-closed case (cosine similarity >=
``prefs.similarity_threshold`` within ``prefs.similarity_cooldown_seconds``), we
skip the expensive investigator ReAct loop and apply the prior case's outcome
directly — subject to the hard invariants below.

Hard invariants (never regress these):
  * Non-negotiable #3: a TRUE_POSITIVE precedent NEVER auto-closes the new
    case.  A high-confidence similarity match on a TP still routes to
    NEEDS_HUMAN (investigator skipped, but a human decides).
  * Non-negotiable #6: the embedding call goes through the single
    ``LLMGateway.embed`` path so it lands in the cost/usage ledger.
  * Non-negotiable #2: a SIMILARITY_SKIP decision is written to the audit log
    with the matched case id as provenance.

When no match is found, or when the feature is disabled
(``prefs.similarity_cache.enabled == False``), returns ``None`` and the caller
proceeds normally through router → investigator.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from ..constants import CaseStatus, DecisionBy, Verdict
from ..models import Case, Cluster

logger = logging.getLogger("tlsoc.engine.case_similarity")


@dataclass
class SimilarityMatch:
    """Returned when a recent closed case is similar enough to skip investigation."""

    matched_case_id: str
    matched_verdict: Verdict
    similarity_score: float
    # The status the NEW case should receive (see hard-invariant note above).
    suggested_status: CaseStatus
    suggested_decision_by: DecisionBy
    # Human-readable sentence for the audit log / UI.
    reason: str


def _build_feature_text(cluster: Cluster) -> str:
    """Build a short, stable text representation of a cluster for embedding.

    We deliberately use only *structural* fields (entity type+value, rule names,
    trigger sentence) — never raw log payloads — so the embedding captures
    *what kind of thing happened*, not attacker-controlled log content.
    This is consistent with the aggregate-then-summarise principle
    (non-negotiable #7) and keeps the embedding space well-structured.
    """
    parts = [
        f"entity_type:{cluster.entity.type.value}",
        f"entity_value:{cluster.entity.value}",
        f"rules:{','.join(sorted(cluster.rule_values))}",
    ]
    if cluster.trigger_reason and cluster.trigger_reason.sentence:
        parts.append(f"trigger:{cluster.trigger_reason.sentence}")
    return " | ".join(parts)


def _build_case_feature_text(case: Case) -> str:
    """Same feature extraction from a stored Case (for indexing into the cache)."""
    parts = [
        f"entity_type:{case.entity.type.value}",
        f"entity_value:{case.entity.value}",
        f"rules:{','.join(sorted(case.rule_ids))}",
    ]
    if case.trigger_reason and case.trigger_reason.sentence:
        parts.append(f"trigger:{case.trigger_reason.sentence}")
    return " | ".join(parts)


async def find_similar_case(
    cluster: Cluster,
    recent_cases: list[Case],
    gateway,           # LLMGateway — typed loosely to avoid a circular import
    prefs,             # Preferences
) -> SimilarityMatch | None:
    """Search ``recent_cases`` for a closed case similar to ``cluster``.

    Returns a ``SimilarityMatch`` when similarity >= threshold, else ``None``.

    ``recent_cases`` should already be pre-filtered to the cooldown window and
    to CLOSED/NEEDS_HUMAN status by the caller — this function does no ES
    queries itself (pure, testable).

    The embedding call is routed through ``gateway.embed`` so:
      - it is logged in the cost/usage ledger (non-negotiable #6), and
      - it degrades gracefully to local hash embeddings when the provider is
        down (gateway.embed handles that fallback transparently).
    """
    cfg = prefs.similarity_cache
    if not cfg.enabled:
        return None
    if not recent_cases:
        return None

    # Build the query feature string.
    query_text = _build_feature_text(cluster)

    # Build candidate feature strings.
    candidate_texts = [_build_case_feature_text(c) for c in recent_cases]

    # Embed everything in one call (minimises latency + ledger entries).
    started = time.perf_counter()
    try:
        vectors = await gateway.embed(
            [query_text] + candidate_texts,
            prefs.embedding_model,
            surface="case_similarity",
        )
    except Exception as exc:  # noqa: BLE001
        # If embedding fails, skip the cache and proceed normally — never drop
        # an alert because the similarity check failed.
        logger.warning("Case similarity embedding failed (%s); skipping cache check", exc)
        return None

    elapsed = (time.perf_counter() - started) * 1000
    logger.debug("Similarity embeddings in %.0f ms (1 query + %d candidates)", elapsed, len(recent_cases))

    query_vec = vectors[0]
    candidate_vecs = vectors[1:]

    # Find the highest-scoring closed case.
    best_score = 0.0
    best_case: Case | None = None
    for case, vec in zip(recent_cases, candidate_vecs):
        score = _cosine(query_vec, vec)
        if score > best_score:
            best_score = score
            best_case = case

    if best_case is None or best_score < cfg.threshold:
        logger.debug(
            "No similarity match (best=%.3f, threshold=%.3f) for entity %s",
            best_score, cfg.threshold, cluster.entity.value,
        )
        return None

    # -----------------------------------------------------------------------
    # Hard invariant (non-negotiable #3):
    # A TRUE_POSITIVE precedent NEVER causes auto-close. We still skip the
    # expensive investigator, but the new case goes to NEEDS_HUMAN so a human
    # makes the final call.  The prior TP case id is surfaced as context.
    # -----------------------------------------------------------------------
    if best_case.verdict == Verdict.TRUE_POSITIVE:
        suggested_status = CaseStatus.NEEDS_HUMAN
        suggested_decision_by = DecisionBy.SYSTEM
        reason = (
            f"Similarity match ({best_score:.2%}) to confirmed TRUE_POSITIVE "
            f"case {best_case.case_id} — routed to human (non-negotiable #3). "
            f"Investigator skipped."
        )
    else:
        # FALSE_POSITIVE or NEEDS_HUMAN precedent — safe to short-circuit.
        suggested_status = CaseStatus.CLOSED
        suggested_decision_by = DecisionBy.AGENT
        reason = (
            f"Similarity match ({best_score:.2%}) to prior {best_case.verdict} "
            f"case {best_case.case_id} (cooldown {cfg.cooldown_seconds}s). "
            f"Investigator skipped to save cost."
        )

    logger.info(
        "Similarity match: entity=%s score=%.3f matched_case=%s verdict=%s → %s",
        cluster.entity.value, best_score, best_case.case_id,
        best_case.verdict, suggested_status.value,
    )

    return SimilarityMatch(
        matched_case_id=best_case.case_id,
        matched_verdict=best_case.verdict or Verdict.NEEDS_HUMAN,
        similarity_score=best_score,
        suggested_status=suggested_status,
        suggested_decision_by=suggested_decision_by,
        reason=reason,
    )


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity in [-1, 1].  Returns 0.0 on degenerate inputs."""
    import math
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)