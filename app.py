"""Search SciFact claims and inspect selected abstract sentences."""

import os

from flask import Flask, render_template, request

from dataset import create_claim_splits, load_corpus
from hybrid_retrieval import combine_rankings
from retrieval import DocumentIndex
from sentences import SentenceSelector, select_sentence_indices
from settings import load_hybrid_settings, load_settings
from synthesis import generate_summary


EXAMPLE_CLAIMS = {
    "PPM1D and p53": "Activation of PPM1D suppresses p53 function.",
    "Cellular aging": "Cellular aging closely links to an older appearance.",
    "Nanoparticle targeting": "Nanoparticles can be targeted against specific cell types by incorporating aptamers into lipid nanoparticles.",
}

DEFAULT_CLAIM = EXAMPLE_CLAIMS["PPM1D and p53"]
METHOD_NAMES = {
    "bm25": "BM25",
    "dirichlet": "Query likelihood (Dirichlet)",
    "semantic": "Semantic",
    "hybrid": "Hybrid (BM25 + semantic)",
}
SENTENCE_METHOD_NAMES = {
    "tfidf": "TF-IDF cosine similarity",
    "logistic": "Logistic regression",
}


def create_app():
    app = Flask(__name__)
    summary_providers = {"gemini": "Gemini"}
    if os.environ.get("RENDER") != "true":
        summary_providers["local"] = "Local model"

    documents_by_id = load_corpus()
    document_index = DocumentIndex(documents_by_id)
    semantic_document_index = None
    sentence_selector = SentenceSelector(documents_by_id)
    fitting_claims, tuning_claims, evaluation_claims = create_claim_splits()
    sentence_selector.fit_classifier(fitting_claims)

    @app.route("/", methods=["GET", "POST"])
    def search():
        nonlocal semantic_document_index

        if request.method == "POST":
            form_data = request.form
        else:
            form_data = request.args

        selected_example = form_data.get("example")
        search_submitted = "claim" in form_data and selected_example is None
        example_text = EXAMPLE_CLAIMS.get(selected_example, DEFAULT_CLAIM)
        if selected_example is not None:
            claim = example_text
        else:
            claim = form_data.get("claim", example_text).strip()
        retrieval_method = form_data.get("retrieval", "both")
        sentence_method = form_data.get("selector", "logistic")
        result_count = form_data.get("count", 3, type=int)
        if retrieval_method not in ["both", "all"] + list(METHOD_NAMES):
            retrieval_method = "both"
        if sentence_method not in SENTENCE_METHOD_NAMES:
            sentence_method = "logistic"

        project_settings = load_settings()
        hybrid_settings = {}
        semantic_model_name = ""
        results = {}
        selections = {}
        message = ""
        summary = None
        summary_error = ""
        summary_methods = []
        summary_method = form_data.get("summary_method", "")
        summary_provider = form_data.get("summary_provider", "gemini")
        summary_paper_ids = []

        if search_submitted and not claim:
            message = "Enter a scientific claim to search."
        elif search_submitted and not 1 <= result_count <= 10:
            message = "Choose between 1 and 10 papers per method."
        elif search_submitted:
            if retrieval_method == "both":
                methods = ["bm25", "dirichlet"]
            elif retrieval_method == "all":
                methods = ["bm25", "hybrid", "dirichlet", "semantic"]
            else:
                methods = [retrieval_method]

            try:
                if "hybrid" in methods:
                    hybrid_settings = load_hybrid_settings()
                if "semantic" in methods or "hybrid" in methods:
                    from semantic_retrieval import SEMANTIC_MODEL_NAME, SemanticDocumentIndex

                    semantic_model_name = SEMANTIC_MODEL_NAME
                    if "hybrid" in methods and hybrid_settings["semantic_model_name"] != SEMANTIC_MODEL_NAME:
                        raise ValueError("The saved hybrid model does not match. Run python evaluate.py --tune-hybrid.")
                    if semantic_document_index is None:
                        semantic_document_index = SemanticDocumentIndex(documents_by_id)

                for method in methods:
                    if method == "bm25":
                        ranking = document_index.rank_bm25(claim, limit=result_count, **project_settings[method])
                    elif method == "dirichlet":
                        ranking = document_index.rank_dirichlet(claim, limit=result_count, **project_settings[method])
                    elif method == "semantic":
                        ranking = semantic_document_index.rank_semantic(claim, limit=result_count)
                    elif method == "hybrid":
                        candidate_depth = hybrid_settings["candidate_depth"]
                        rrf_constant = hybrid_settings["rrf_constant"]
                        bm25_ranking = document_index.rank_bm25(claim, limit=candidate_depth, **hybrid_settings["bm25"])
                        semantic_ranking = semantic_document_index.rank_semantic(claim, limit=candidate_depth)
                        ranking = combine_rankings(bm25_ranking, semantic_ranking, candidate_depth=candidate_depth, rrf_constant=rrf_constant, limit=result_count)

                    papers = []
                    for document_id in ranking:
                        paper = documents_by_id[document_id]
                        papers.append(paper)
                        if document_id not in selections:
                            if sentence_method == "tfidf":
                                scores = sentence_selector.score_tfidf(claim, document_id)
                            else:
                                scores = sentence_selector.score_logistic(claim, document_id)
                            selections[document_id] = select_sentence_indices(scores, project_settings[sentence_method])
                    results[method] = papers
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                results = {}
                message = f"Cannot run the selected methods: {error}"

            if not message and not any(results.values()):
                message = "No papers were returned. Try a different scientific claim."

        for method, papers in results.items():
            if papers:
                summary_methods.append(method)

        if summary_methods and request.method == "GET":
            summary_method = summary_methods[0]

        if request.method == "POST" and form_data.get("action") == "summarize" and summary_methods:
            try:
                if summary_method not in summary_methods:
                    raise ValueError("Choose a retrieval method with results to summarize.")

                if form_data.get("summary_provider") not in summary_providers:
                    raise ValueError("Choose an available summary provider.")

                summary_papers = results[summary_method][:3]
                summary = generate_summary(claim, summary_papers, provider=summary_provider)

                for paper in summary_papers:
                    summary_paper_ids.append(paper["doc_id"])
            except Exception as error:
                summary_error = f"Cannot generate summary: {error}"

        return render_template(
            "search.html",
            claim=claim,
            example_claims=EXAMPLE_CLAIMS,
            retrieval_method=retrieval_method,
            sentence_method=sentence_method,
            result_count=result_count,
            corpus_count=len(documents_by_id),
            method_names=METHOD_NAMES,
            sentence_method_names=SENTENCE_METHOD_NAMES,
            project_settings=project_settings,
            hybrid_settings=hybrid_settings,
            semantic_model_name=semantic_model_name,
            results=results,
            selections=selections,
            message=message,
            summary=summary,
            summary_error=summary_error,
            summary_methods=summary_methods,
            summary_method=summary_method,
            summary_provider=summary_provider,
            summary_providers=summary_providers,
            summary_paper_ids=summary_paper_ids,
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8000, debug=False, use_reloader=False, threaded=False)
