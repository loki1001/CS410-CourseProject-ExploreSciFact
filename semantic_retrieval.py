"""Retrieve SciFact papers using semantic similarity."""

import numpy as np
from sentence_transformers import SentenceTransformer

from download_data import SCIFACT_DATA_DIRECTORY


SEMANTIC_MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
SCIFACT_EMBEDDINGS_PATH = SCIFACT_DATA_DIRECTORY / "semantic_embeddings.npz"


class SemanticDocumentIndex:
    """Store paper embeddings and compare them with a claim."""

    def __init__(self, documents_by_id, rebuild_embeddings=False):
        self.document_ids = sorted(documents_by_id)
        self.model = SentenceTransformer(SEMANTIC_MODEL_NAME, device="cpu")

        embeddings_loaded = False
        saved_embeddings_exist = SCIFACT_EMBEDDINGS_PATH.is_file()

        if saved_embeddings_exist and not rebuild_embeddings:
            with np.load(SCIFACT_EMBEDDINGS_PATH) as saved_data:
                saved_document_ids = saved_data["document_ids"].tolist()
                saved_model_name = saved_data["model_name"].item()

                document_ids_match = saved_document_ids == self.document_ids
                model_name_matches = saved_model_name == SEMANTIC_MODEL_NAME

                if document_ids_match and model_name_matches:
                    self.document_embeddings = saved_data["document_embeddings"]
                    embeddings_loaded = True

        if not embeddings_loaded:
            document_texts = []

            for document_id in self.document_ids:
                document = documents_by_id[document_id]

                title = document["title"]
                abstract_sentences = document["abstract"]

                title_and_abstract = [title] + abstract_sentences
                document_text = " ".join(title_and_abstract)

                document_texts.append(document_text)

            self.document_embeddings = self.model.encode(document_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)

            np.savez_compressed(SCIFACT_EMBEDDINGS_PATH, document_ids=self.document_ids, model_name=SEMANTIC_MODEL_NAME, document_embeddings=self.document_embeddings)

    def score_semantic(self, claim):
        """Return one similarity score per paper."""
        claim_embedding = self.model.encode(claim, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

        scores = np.dot(self.document_embeddings, claim_embedding)
        return scores

    def rank_semantic(self, claim, limit=10):
        """Return paper IDs ordered by semantic similarity."""
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("The result limit must be a positive integer.")

        scores = self.score_semantic(claim)
        ranked_rows = np.argsort(-scores, kind="stable")
        ranked_document_ids = []

        for row in ranked_rows[:limit]:
            document_id = self.document_ids[row]
            ranked_document_ids.append(document_id)

        return ranked_document_ids
