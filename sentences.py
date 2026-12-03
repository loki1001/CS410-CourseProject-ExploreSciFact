"""Select original abstract sentences using TF-IDF or logistic regression."""

import math

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from dataset import get_evidence_sentence_indices
from retrieval import tokenize


# Start with the thresholds saved in the Version B reference.
TFIDF_THRESHOLD = 0.2


def get_token_bigrams(tokens):
    """Collect unique adjacent token pairs, such as ('p53', 'function')."""
    bigrams = set()

    for token_index in range(len(tokens) - 1):
        bigram = (tokens[token_index], tokens[token_index + 1])
        bigrams.add(bigram)

    return bigrams


class SentenceSelector:
    """Index abstract sentences and fit an evidence-sentence classifier."""

    def __init__(self, documents_by_id):
        self.sentence_spans = {}
        self.sentence_tokens = []
        sentences = []

        for document_id in sorted(documents_by_id):
            document = documents_by_id[document_id]
            first_sentence_row = len(sentences)

            for sentence in document["abstract"]:
                sentences.append(sentence)
                self.sentence_tokens.append(tokenize(sentence))

            self.sentence_spans[document_id] = slice(first_sentence_row, len(sentences))

        if not sentences:
            raise ValueError("Cannot build a sentence index without abstract sentences.")

        self.vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.sentence_vectors = self.vectorizer.fit_transform(sentences).tocsr()
        self.classifier = LogisticRegression(max_iter=300, class_weight="balanced")

    def score_tfidf(self, claim, document_id):
        """Return similarities in the abstract's original sentence order."""
        sentence_span = self.sentence_spans[document_id]
        claim_vector = self.vectorizer.transform([claim])
        similarities = self.sentence_vectors[sentence_span] @ claim_vector.T
        return similarities.toarray().ravel()

    def build_features(self, claim, document_id):
        """Return four similarity features for each original abstract sentence."""
        similarities = self.score_tfidf(claim, document_id)
        claim_tokens = tokenize(claim)
        claim_terms = set(claim_tokens)
        claim_bigrams = get_token_bigrams(claim_tokens)
        sentence_span = self.sentence_spans[document_id]
        feature_rows = []

        for sentence_index, sentence_tokens in enumerate(self.sentence_tokens[sentence_span]):
            sentence_terms = set(sentence_tokens)
            sentence_bigrams = get_token_bigrams(sentence_tokens)
            common_term_count = len(claim_terms.intersection(sentence_terms))
            common_bigram_count = len(claim_bigrams.intersection(sentence_bigrams))

            claim_word_coverage = common_term_count / max(1, len(claim_terms))
            sentence_word_coverage = common_term_count / max(1, len(sentence_terms))
            claim_bigram_coverage = common_bigram_count / max(1, len(claim_bigrams))
            feature_rows.append((
                similarities[sentence_index],
                claim_word_coverage,
                sentence_word_coverage,
                claim_bigram_coverage,
            ))

        return np.asarray(feature_rows, dtype=float).reshape(-1, 4)

    def create_labeled_examples(self, claims):
        """Label sentences in each supplied claim's cited abstracts."""
        feature_rows = []
        labels = []

        for claim in claims:
            for document_id in claim["cited_doc_ids"]:
                document_features = self.build_features(claim["claim"], document_id)
                evidence_indices = get_evidence_sentence_indices(claim, document_id)

                for sentence_index, sentence_features in enumerate(document_features):
                    feature_rows.append(sentence_features)
                    is_evidence_sentence = sentence_index in evidence_indices
                    labels.append(is_evidence_sentence)

        return (
            np.asarray(feature_rows, dtype=float).reshape(-1, 4),
            np.asarray(labels, dtype=bool),
        )

    def fit_classifier(self, fitting_claims):
        """Fit the evidence-sentence classifier using only the supplied claims."""
        features, labels = self.create_labeled_examples(fitting_claims)
        if len(labels) == 0:
            raise ValueError("Classifier fitting requires labeled sentence examples.")
        if len(np.unique(labels)) < 2:
            raise ValueError("Classifier fitting requires both positive and negative examples.")

        self.classifier.fit(features, labels)

    def score_logistic(self, claim, document_id):
        """Return fitted-model evidence scores in original sentence order."""
        check_is_fitted(self.classifier)
        features = self.build_features(claim, document_id)
        if len(features) == 0:
            return np.empty(0)

        class_probabilities = self.classifier.predict_proba(features)

        # Column 1 contains the positive evidence-class scores.
        evidence_scores = class_probabilities[:, 1]

        return evidence_scores


def select_sentence_indices(sentence_scores, threshold=TFIDF_THRESHOLD):
    """Select every sentence meeting the threshold, preserving original indices."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The sentence threshold must be finite and between zero and one.")

    selected_indices = []

    for sentence_index, score in enumerate(sentence_scores):
        if score >= threshold:
            selected_indices.append(sentence_index)

    return selected_indices
