"""Search SciFact titles and abstracts with BM25 or Dirichlet query likelihood."""

import math
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)

# Start with the settings saved in the Version B reference.
BM25_K1 = 2.0
BM25_B = 0.25
DIRICHLET_MU = 1000.0


def tokenize(text):
    """Keep lowercase sequences of letters and numbers, excluding underscores."""
    return TOKEN_PATTERN.findall(text.lower())


class DocumentIndex:
    """Store term counts and corpus statistics for document retrieval."""

    def __init__(self, documents_by_id):
        if not documents_by_id:
            raise ValueError("Cannot build an index from an empty corpus.")

        self.document_ids = sorted(documents_by_id)
        document_texts = []

        for document_id in self.document_ids:
            document = documents_by_id[document_id]
            document_text = " ".join([document["title"]] + document["abstract"])
            document_texts.append(document_text)

        self.vectorizer = CountVectorizer(analyzer=tokenize)
        self.term_counts = self.vectorizer.fit_transform(document_texts).tocsc()
        self.document_lengths = np.asarray(self.term_counts.sum(axis=1)).ravel()
        self.average_document_length = self.document_lengths.mean()
        self.relative_document_lengths = (
            self.document_lengths / self.average_document_length
        )
        collection_term_counts = np.asarray(self.term_counts.sum(axis=0)).ravel()
        self.collection_term_probabilities = (
            collection_term_counts / self.document_lengths.sum()
        )

        # In CSC format, each column lists the documents containing one term.
        document_frequencies = np.diff(self.term_counts.indptr)
        document_count = len(self.document_ids)
        self.inverse_document_frequencies = np.log1p(
            (document_count - document_frequencies + 0.5)
            / (document_frequencies + 0.5)
        )

    def count_query_terms(self, claim):
        """Count claim tokens that occur in the corpus vocabulary."""
        vocabulary = self.vectorizer.vocabulary_
        query_term_counts = {}

        for token in tokenize(claim):
            term_index = vocabulary.get(token)
            if term_index is not None:
                query_term_counts[term_index] = (
                    query_term_counts.get(term_index, 0) + 1
                )

        return query_term_counts

    def score_bm25(self, claim, k1=BM25_K1, b=BM25_B):
        """Return one BM25 score per document, ordered by self.document_ids."""
        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("BM25 k1 must be finite and at least zero.")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 b must be between zero and one.")

        query_term_counts = self.count_query_terms(claim)
        scores = np.zeros(len(self.document_ids))

        for term_index, query_frequency in query_term_counts.items():
            column_start = self.term_counts.indptr[term_index]
            column_end = self.term_counts.indptr[term_index + 1]
            document_rows = self.term_counts.indices[column_start:column_end]
            term_frequencies = self.term_counts.data[column_start:column_end]

            length_normalization = k1 * (
                1 - b + b * self.relative_document_lengths[document_rows]
            )
            term_scores = (
                query_frequency
                * self.inverse_document_frequencies[term_index]
                * term_frequencies
                * (k1 + 1)
                / (term_frequencies + length_normalization)
            )
            scores[document_rows] += term_scores

        return scores

    def rank_bm25(self, claim, k1=BM25_K1, b=BM25_B, limit=10):
        """Return up to limit paper IDs with positive BM25 scores."""
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("The result limit must be a positive integer.")

        scores = self.score_bm25(claim, k1=k1, b=b)
        ranked_rows = np.argsort(-scores, kind="stable")
        ranked_document_ids = []

        for row in ranked_rows:
            if scores[row] <= 0:
                break
            ranked_document_ids.append(self.document_ids[row])
            if len(ranked_document_ids) == limit:
                break

        return ranked_document_ids

    def score_dirichlet(self, claim, mu=DIRICHLET_MU):
        """Return query-likelihood scores with the query-only constant removed."""
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError("Dirichlet mu must be finite and greater than zero.")

        query_term_counts = self.count_query_terms(claim)
        query_length = sum(query_term_counts.values())

        # Every paper receives the length contribution, including nonmatches.
        scores = -query_length * np.log1p(self.document_lengths / mu)

        for term_index, query_frequency in query_term_counts.items():
            column_start = self.term_counts.indptr[term_index]
            column_end = self.term_counts.indptr[term_index + 1]
            document_rows = self.term_counts.indices[column_start:column_end]
            term_frequencies = self.term_counts.data[column_start:column_end]

            background_count = mu * self.collection_term_probabilities[term_index]
            scores[document_rows] += query_frequency * np.log1p(
                term_frequencies / background_count
            )

        return scores

    def rank_dirichlet(self, claim, mu=DIRICHLET_MU, limit=10):
        """Rank all papers by smoothed query likelihood, including negative scores."""
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("The result limit must be a positive integer.")

        scores = self.score_dirichlet(claim, mu=mu)
        if not self.count_query_terms(claim):
            return []

        ranked_rows = np.argsort(-scores, kind="stable")
        ranked_document_ids = []

        for row in ranked_rows[:limit]:
            ranked_document_ids.append(self.document_ids[row])

        return ranked_document_ids
