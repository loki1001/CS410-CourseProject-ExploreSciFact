"""Combine BM25 and semantic document rankings."""

import math


def combine_rankings(bm25_ranking, semantic_ranking, candidate_depth=100, rrf_constant=60, limit=10):
    """Combine candidates from both methods using reciprocal rank fusion."""
    if not isinstance(candidate_depth, int) or candidate_depth < 1:
        raise ValueError("The candidate depth must be a positive integer.")
    if not math.isfinite(rrf_constant) or rrf_constant < 0:
        raise ValueError("The RRF constant must be finite and at least zero.")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("The result limit must be a positive integer.")

    combined_scores = {}

    for ranking in [bm25_ranking[:candidate_depth], semantic_ranking[:candidate_depth]]:
        for rank, document_id in enumerate(ranking, start=1):
            if document_id not in combined_scores:
                combined_scores[document_id] = 0.0

            rank_score = 1 / (rrf_constant + rank)
            combined_scores[document_id] += rank_score

    ranked_document_ids = sorted(combined_scores, key=lambda document_id: (-combined_scores[document_id], document_id))

    return ranked_document_ids[:limit]
