"""Retrieve papers and display TF-IDF or logistic regression sentence selections."""

import argparse
import math

from dataset import create_claim_splits, load_corpus
from hybrid_retrieval import combine_rankings
from retrieval import DocumentIndex
from sentences import SentenceSelector, select_sentence_indices
from settings import load_hybrid_settings, load_settings
from synthesis import generate_summary


def main():
    parser = argparse.ArgumentParser(description="Search SciFact and mark sentences using TF-IDF or logistic regression.")
    parser.add_argument("--claim", required=True, help="Scientific claim to search for.")
    parser.add_argument("--method", choices=["bm25", "dirichlet", "semantic", "hybrid"], default="bm25", help="Document retrieval method (default: bm25).")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum papers (default: 10).")
    parser.add_argument("--k1", type=float, help="BM25 term-frequency parameter (default: saved setting).")
    parser.add_argument("--b", type=float, help="BM25 document-length parameter (default: saved setting).")
    parser.add_argument("--mu", type=float, help="Dirichlet smoothing parameter (default: saved setting).")
    parser.add_argument("--sentence-method", choices=["tfidf", "logistic"], default="tfidf", help="Sentence selection method (default: tfidf).")
    parser.add_argument("--sentence-threshold", type=float, help="Minimum selection score (default: saved value for the sentence method).")
    parser.add_argument("--summarize", action="store_true", help="Generate a cited summary from up to the first three retrieved papers.")
    parser.add_argument("--summary-provider", choices=["local", "gemini"], default="local", help="Summary provider (default: local).")
    parser.add_argument("--summary-model", help="Optional model name for the selected summary provider.")
    arguments = parser.parse_args()

    if not arguments.claim.strip():
        parser.error("Enter a scientific claim to search.")

    try:
        project_settings = load_settings()
        bm25_parameters = project_settings["bm25"]
        if arguments.method == "hybrid":
            hybrid_settings = load_hybrid_settings()
            bm25_parameters = hybrid_settings["bm25"]
    except (OSError, ValueError) as error:
        parser.error(f"Cannot load settings: {error}")

    if arguments.k1 is None:
        arguments.k1 = bm25_parameters["k1"]
    if arguments.b is None:
        arguments.b = bm25_parameters["b"]
    if arguments.mu is None:
        arguments.mu = float(project_settings["dirichlet"]["mu"])
    if arguments.sentence_threshold is None:
        arguments.sentence_threshold = project_settings[arguments.sentence_method]

    if (
        not math.isfinite(arguments.sentence_threshold)
        or not 0 <= arguments.sentence_threshold <= 1
    ):
        parser.error("The sentence threshold must be finite and between zero and one.")

    documents_by_id = load_corpus()

    try:
        if arguments.method == "semantic":
            from semantic_retrieval import SEMANTIC_MODEL_NAME, SemanticDocumentIndex
            document_index = SemanticDocumentIndex(documents_by_id)
        elif arguments.method == "hybrid":
            from semantic_retrieval import SEMANTIC_MODEL_NAME, SemanticDocumentIndex
            if hybrid_settings["semantic_model_name"] != SEMANTIC_MODEL_NAME:
                raise ValueError("The saved hybrid model does not match. Run python evaluate.py --tune-hybrid.")
            document_index = DocumentIndex(documents_by_id)
            semantic_document_index = SemanticDocumentIndex(documents_by_id)
        else:
            document_index = DocumentIndex(documents_by_id)

        if arguments.method == "bm25":
            ranked_document_ids = document_index.rank_bm25(arguments.claim, k1=arguments.k1, b=arguments.b, limit=arguments.top_k)
        elif arguments.method == "dirichlet":
            ranked_document_ids = document_index.rank_dirichlet(arguments.claim, mu=arguments.mu, limit=arguments.top_k)
        elif arguments.method == "semantic":
            ranked_document_ids = document_index.rank_semantic(arguments.claim, limit=arguments.top_k)
        elif arguments.method == "hybrid":
            candidate_depth = hybrid_settings["candidate_depth"]
            rrf_constant = hybrid_settings["rrf_constant"]
            bm25_ranking = document_index.rank_bm25(arguments.claim, k1=arguments.k1, b=arguments.b, limit=candidate_depth)
            semantic_ranking = semantic_document_index.rank_semantic(arguments.claim, limit=candidate_depth)
            ranked_document_ids = combine_rankings(bm25_ranking, semantic_ranking, candidate_depth=candidate_depth, rrf_constant=rrf_constant, limit=arguments.top_k)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Claim: {arguments.claim}")
    if arguments.method == "bm25":
        print(f"Document retrieval: BM25, k1={arguments.k1}, b={arguments.b}")
    elif arguments.method == "dirichlet":
        print(f"Document retrieval: Dirichlet query likelihood, mu={arguments.mu}")
    elif arguments.method == "semantic":
        print(f"Document retrieval: semantic similarity, model={SEMANTIC_MODEL_NAME}")
    elif arguments.method == "hybrid":
        print(f"Document retrieval: BM25 + semantic RRF, k1={arguments.k1}, b={arguments.b}, candidate_depth={candidate_depth}, rrf_constant={rrf_constant}, model={SEMANTIC_MODEL_NAME}")
    print(f"Searching {len(documents_by_id):,} research abstracts.")

    if not ranked_document_ids:
        print("No papers were returned.")
        return

    sentence_selector = SentenceSelector(documents_by_id)
    if arguments.sentence_method == "tfidf":
        print(f"Sentence selection: TF-IDF similarity, threshold={arguments.sentence_threshold}")
        print("Sentence indices are zero-based; [SELECTED] marks TF-IDF predictions.")
        score_label = "TF-IDF"
    else:
        fitting_claims, tuning_claims, evaluation_claims = create_claim_splits()

        # Only fitting claims are used to train the classifier.
        sentence_selector.fit_classifier(fitting_claims)
        print(f"Classifier fitted using {len(fitting_claims)} fitting claims.")
        print(f"Sentence selection: logistic regression, threshold={arguments.sentence_threshold}")
        print("Sentence indices are zero-based; [SELECTED] marks classifier predictions.")
        score_label = "Logistic score"

    for rank, document_id in enumerate(ranked_document_ids, start=1):
        document = documents_by_id[document_id]
        if arguments.sentence_method == "tfidf":
            sentence_scores = sentence_selector.score_tfidf(arguments.claim, document_id)
        else:
            sentence_scores = sentence_selector.score_logistic(arguments.claim, document_id)
        selected_indices = select_sentence_indices(sentence_scores, threshold=arguments.sentence_threshold)

        print()
        print(f"{rank}. [{document_id}] {document['title']}")
        if not document["abstract"]:
            print("No abstract sentences.")
            continue
        if not selected_indices:
            if arguments.sentence_method == "tfidf":
                print("No sentences meet the TF-IDF threshold.")
            else:
                print("No sentences meet the logistic regression threshold.")

        for sentence_index, sentence in enumerate(document["abstract"]):
            score = sentence_scores[sentence_index]
            score_text = f"{score_label}={score:.3f}"
            if sentence_index in selected_indices:
                print(f"[{sentence_index}]", "[SELECTED]", score_text, sentence)
            else:
                print(f"[{sentence_index}]", score_text, sentence)

    if arguments.summarize:
        summary_papers = []

        for document_id in ranked_document_ids[:3]:
            summary_papers.append(documents_by_id[document_id])

        try:
            summary = generate_summary(arguments.claim, summary_papers, provider=arguments.summary_provider, model_name=arguments.summary_model)
        except Exception as error:
            parser.exit(status=1, message=f"\nCannot generate summary: {error}\n")

        print()
        print(f"Generated summary ({arguments.summary_provider})")
        print("Source paper IDs:", ranked_document_ids[:3])

        if arguments.summary_model is not None:
            print("Summary model:", arguments.summary_model)

        print("Citations use [document ID:zero-based sentence index].")

        if not summary["statements"]:
            print("The model found insufficient relevant information in these abstracts.")
        else:
            for statement in summary["statements"]:
                citation_labels = []

                for citation in statement["citations"]:
                    citation_labels.append(f"[{citation['document_id']}:{citation['sentence_index']}]")

                print(statement["text"], " ".join(citation_labels))


if __name__ == "__main__":
    main()
