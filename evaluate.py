"""Tune on tuning claims or evaluate saved settings on project evaluation claims."""

import argparse
import json
import math
from time import perf_counter

import numpy as np

from dataset import SPLIT_RANDOM_SEED, create_claim_splits, load_corpus
from download_data import PROJECT_DIRECTORY
from hybrid_retrieval import combine_rankings
from retrieval import DocumentIndex
from sentences import SentenceSelector
from settings import (
    BM25_B_VALUES,
    BM25_K1_VALUES,
    SETTINGS_PATH,
    load_hybrid_settings,
    load_settings,
    save_settings,
    validate_settings,
)


RESULTS_DIRECTORY = PROJECT_DIRECTORY / "results"


def calculate_ranking_metrics(ranked_document_ids, relevant_document_ids):
    """Calculate binary nDCG@10 and Recall@10 for one claim."""
    relevant_document_ids = set(relevant_document_ids)
    if not relevant_document_ids:
        raise ValueError("Ranking metrics require at least one annotated relevant paper.")

    discounted_gain = 0.0
    retrieved_relevant_ids = set()
    for rank, document_id in enumerate(ranked_document_ids[:10], start=1):
        if document_id in relevant_document_ids and document_id not in retrieved_relevant_ids:
            discounted_gain += 1 / math.log2(rank + 1)
            retrieved_relevant_ids.add(document_id)

    ideal_gain = 0.0
    for rank in range(1, min(10, len(relevant_document_ids)) + 1):
        ideal_gain += 1 / math.log2(rank + 1)

    return {
        "ndcg_at_10": discounted_gain / ideal_gain,
        "recall_at_10": len(retrieved_relevant_ids) / len(relevant_document_ids),
    }


def calculate_retrieval_metrics(document_index, claims, method, parameters, semantic_document_index=None):
    """Average per-claim metrics over claims with annotated relevant papers."""
    if method not in ["bm25", "dirichlet", "semantic", "hybrid"]:
        raise ValueError(f"Unknown retrieval method: {method}")
    if method == "hybrid" and semantic_document_index is None:
        raise ValueError("Hybrid evaluation requires a semantic document index.")

    per_claim_results = []
    skipped_claim_count = 0
    total_ndcg = 0.0
    total_recall = 0.0

    for claim in claims:
        relevant_document_ids = set()
        for document_id in claim["evidence"]:
            relevant_document_ids.add(int(document_id))
        if not relevant_document_ids:
            skipped_claim_count += 1
            continue

        if method == "bm25":
            ranking = document_index.rank_bm25(claim["claim"], limit=10, **parameters)

        elif method == "dirichlet":
            ranking = document_index.rank_dirichlet(claim["claim"], limit=10, **parameters)

        elif method == "semantic":
            ranking = document_index.rank_semantic(claim["claim"], limit=10)

        elif method == "hybrid":
            candidate_depth = parameters["candidate_depth"]
            rrf_constant = parameters["rrf_constant"]
            bm25_ranking = document_index.rank_bm25(claim["claim"], limit=candidate_depth, **parameters["bm25"])
            semantic_ranking = semantic_document_index.rank_semantic(claim["claim"], limit=candidate_depth)
            ranking = combine_rankings(bm25_ranking, semantic_ranking, candidate_depth=candidate_depth, rrf_constant=rrf_constant, limit=10)

        metrics = calculate_ranking_metrics(ranking, relevant_document_ids)
        total_ndcg += metrics["ndcg_at_10"]
        total_recall += metrics["recall_at_10"]
        per_claim_results.append({
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "relevant_document_ids": sorted(relevant_document_ids),
            "ranked_document_ids": ranking,
            "ndcg_at_10": metrics["ndcg_at_10"],
            "recall_at_10": metrics["recall_at_10"],
        })

    evaluated_claim_count = len(per_claim_results)
    if evaluated_claim_count == 0:
        raise ValueError("Retrieval evaluation requires claims with annotated evidence.")

    summary = {
        "ndcg_at_10": total_ndcg / evaluated_claim_count,
        "recall_at_10": total_recall / evaluated_claim_count,
        "evaluated_claim_count": evaluated_claim_count,
        "skipped_claim_count": skipped_claim_count,
    }
    return summary, per_claim_results


def calculate_sentence_metrics(labels, scores, threshold):
    """Pool binary sentence decisions and count annotation matches and misses."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or len(labels) == 0:
        raise ValueError("Sentence metrics require matching, nonempty one-dimensional labels and scores.")
    if not np.isfinite(scores).all():
        raise ValueError("Sentence scores must be finite.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The sentence threshold must be finite and between zero and one.")

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    for label, score in zip(labels, scores):
        is_selected = score >= threshold
        if label and is_selected:
            true_positives += 1
        elif not label and is_selected:
            false_positives += 1
        elif label and not is_selected:
            false_negatives += 1

    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * true_positives / max(1, 2 * true_positives + false_positives + false_negatives)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "sentence_count": len(labels),
        "positive_sentence_count": int(labels.sum()),
        "predicted_positive_count": true_positives + false_positives,
    }


def score_sentence_features(sentence_selector, features, method):
    """Reuse a feature matrix when comparing sentence methods and thresholds."""
    if method == "tfidf":
        return features[:, 0]
    if method == "logistic":
        class_probabilities = sentence_selector.classifier.predict_proba(features)
        return class_probabilities[:, 1]
    raise ValueError(f"Unknown sentence method: {method}")


def tune_parameters(document_index, sentence_selector, tuning_claims):
    """Select settings on tuning claims, keeping the first candidate on ties."""
    parameter_grids = {"bm25": [], "dirichlet": []}
    for k1 in BM25_K1_VALUES:
        for b in BM25_B_VALUES:
            parameter_grids["bm25"].append({"k1": k1, "b": b})
    for mu in [50, 100, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]:
        parameter_grids["dirichlet"].append({"mu": mu})

    selected_settings = {}
    tuning_results = {"document_retrieval": {}, "sentence_selection": {}}
    for method, candidates in parameter_grids.items():
        candidate_results = []
        best_score = -1.0
        for parameters in candidates:
            summary, per_claim_results = calculate_retrieval_metrics(document_index, tuning_claims, method, parameters)
            candidate_results.append({"parameters": parameters, "metrics": summary})
            if summary["ndcg_at_10"] > best_score:
                best_score = summary["ndcg_at_10"]
                selected_settings[method] = parameters
        tuning_results["document_retrieval"][method] = candidate_results

    features, labels = sentence_selector.create_labeled_examples(tuning_claims)
    for method in ["tfidf", "logistic"]:
        scores = score_sentence_features(sentence_selector, features, method)
        candidate_results = []
        best_score = -1.0
        for percentage in range(101):
            threshold = percentage / 100
            metrics = calculate_sentence_metrics(labels, scores, threshold)
            candidate_results.append({"threshold": threshold, "metrics": metrics})
            if metrics["f1"] > best_score:
                best_score = metrics["f1"]
                selected_settings[method] = threshold
        tuning_results["sentence_selection"][method] = candidate_results

    validate_settings(selected_settings)
    return selected_settings, tuning_results


def tune_hybrid_parameters(document_index, semantic_document_index, tuning_claims, bm25_parameters):
    """Select hybrid settings by tuning nDCG@10, keeping the first on ties."""
    candidate_depth_values = [10, 50, 100, 500]
    rrf_constant_values = [0, 20, 60, 100]
    max_candidate_depth = max(candidate_depth_values)

    claim_rankings = []
    for claim in tuning_claims:
        relevant_document_ids = set()
        for document_id in claim["evidence"]:
            relevant_document_ids.add(int(document_id))
        if not relevant_document_ids:
            continue

        bm25_ranking = document_index.rank_bm25(claim["claim"], limit=max_candidate_depth, **bm25_parameters)
        semantic_ranking = semantic_document_index.rank_semantic(claim["claim"], limit=max_candidate_depth)
        claim_rankings.append({
            "relevant_document_ids": relevant_document_ids,
            "bm25_ranking": bm25_ranking,
            "semantic_ranking": semantic_ranking,
        })

    if not claim_rankings:
        raise ValueError("Hybrid tuning requires claims with annotated evidence.")

    best_parameters = {}
    best_score = -1.0
    tuning_results = []

    for candidate_depth in candidate_depth_values:
        for rrf_constant in rrf_constant_values:
            total_ndcg = 0.0
            total_recall = 0.0

            for claim_ranking in claim_rankings:
                ranking = combine_rankings(claim_ranking["bm25_ranking"], claim_ranking["semantic_ranking"], candidate_depth=candidate_depth, rrf_constant=rrf_constant)
                metrics = calculate_ranking_metrics(ranking, claim_ranking["relevant_document_ids"])
                total_ndcg += metrics["ndcg_at_10"]
                total_recall += metrics["recall_at_10"]

            summary = {
                "ndcg_at_10": total_ndcg / len(claim_rankings),
                "recall_at_10": total_recall / len(claim_rankings),
                "evaluated_claim_count": len(claim_rankings),
                "skipped_claim_count": len(tuning_claims) - len(claim_rankings),
            }
            parameters = {"candidate_depth": candidate_depth, "rrf_constant": rrf_constant}
            tuning_results.append({"parameters": parameters, "metrics": summary})

            if summary["ndcg_at_10"] > best_score:
                best_score = summary["ndcg_at_10"]
                best_parameters = parameters

    return best_parameters, tuning_results


def write_json_file(file_path, records):
    """Replace a generated JSON file after its complete contents are written."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_path.replace(file_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Tune and save settings, then exit without evaluation.")
    parser.add_argument("--tune-hybrid", action="store_true", help="Tune hybrid fusion using saved BM25 settings, then exit.")
    parser.add_argument("--include-semantic", action="store_true", help="Also evaluate semantic document retrieval.")
    parser.add_argument("--include-hybrid", action="store_true", help="Also evaluate semantic and hybrid document retrieval.")
    arguments = parser.parse_args()

    if arguments.tune and arguments.include_semantic:
        parser.error("--include-semantic cannot be combined with --tune.")

    if arguments.tune_hybrid and (arguments.tune or arguments.include_semantic):
        parser.error("--tune-hybrid cannot be combined with --tune or --include-semantic.")

    if arguments.include_hybrid and (arguments.tune or arguments.tune_hybrid):
        parser.error("--include-hybrid cannot be combined with --tune or --tune-hybrid.")

    started_at = perf_counter()

    if not arguments.tune:
        try:
            project_settings = load_settings()
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load settings: {error}. Run python evaluate.py --tune if needed.")

    if arguments.include_hybrid:
        try:
            hybrid_settings = load_hybrid_settings()
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load hybrid settings: {error}. Run python evaluate.py --tune-hybrid if needed.")

    documents_by_id = load_corpus()
    fitting_claims, tuning_claims, evaluation_claims = create_claim_splits()
    document_index = DocumentIndex(documents_by_id)

    if arguments.tune_hybrid:
        from semantic_retrieval import SEMANTIC_MODEL_NAME, SemanticDocumentIndex

        semantic_document_index = SemanticDocumentIndex(documents_by_id)
        hybrid_parameters, hybrid_tuning_results = tune_hybrid_parameters(document_index, semantic_document_index, tuning_claims, project_settings["bm25"])
        hybrid_settings = {
            "bm25": project_settings["bm25"],
            "candidate_depth": hybrid_parameters["candidate_depth"],
            "rrf_constant": hybrid_parameters["rrf_constant"],
            "semantic_model_name": SEMANTIC_MODEL_NAME,
        }
        save_settings({"hybrid": hybrid_settings})
        report = {
            "scored_partition": "tuning",
            "split_random_seed": SPLIT_RANDOM_SEED,
            "settings": hybrid_settings,
            "tuning_trials": hybrid_tuning_results,
            "elapsed_seconds": perf_counter() - started_at,
        }
        report_path = RESULTS_DIRECTORY / "tuning-hybrid.json"
        write_json_file(report_path, report)
        print("Selected hybrid settings:", json.dumps(hybrid_parameters))
        print(f"Saved hybrid settings: {SETTINGS_PATH}")
        print(f"Saved hybrid tuning trials: {report_path}")
        return

    sentence_selector = SentenceSelector(documents_by_id)
    sentence_selector.fit_classifier(fitting_claims)

    print(f"{len(documents_by_id):,} abstracts | {len(fitting_claims)} fitting / {len(tuning_claims)} tuning / {len(evaluation_claims)} evaluation claims")
    if arguments.tune:
        project_settings, tuning_results = tune_parameters(document_index, sentence_selector, tuning_claims)
        save_settings(project_settings)
        report = {
            "scored_partition": "tuning",
            "split_random_seed": SPLIT_RANDOM_SEED,
            "settings": project_settings,
            "tuning_trials": tuning_results,
            "elapsed_seconds": perf_counter() - started_at,
        }
        report_path = RESULTS_DIRECTORY / "tuning.json"
        write_json_file(report_path, report)
        print("Selected settings:", json.dumps(project_settings))
        print(f"Saved settings: {SETTINGS_PATH}")
        print(f"Saved tuning trials: {report_path}")
        print("Tuning complete. Run python evaluate.py to evaluate these saved settings.")
        return

    report = {
        "scored_partition": "evaluation",
        "split_random_seed": SPLIT_RANDOM_SEED,
        "settings": project_settings,
        "document_retrieval": {},
        "retrieval_per_claim": {},
    }
    print("Saved settings:", json.dumps(project_settings))
    print("Document retrieval: mean over evaluation claims with annotated evidence")
    print("method", "nDCG@10", "Recall@10", "included", "skipped")
    for method in ["bm25", "dirichlet"]:
        summary, per_claim_results = calculate_retrieval_metrics(document_index, evaluation_claims, method, project_settings[method])
        report["document_retrieval"][method] = summary
        report["retrieval_per_claim"][method] = per_claim_results
        print(method, f"{summary['ndcg_at_10']:.4f}", f"{summary['recall_at_10']:.4f}", summary["evaluated_claim_count"], summary["skipped_claim_count"])

    if arguments.include_semantic or arguments.include_hybrid:
        from semantic_retrieval import SEMANTIC_MODEL_NAME, SemanticDocumentIndex

        if arguments.include_hybrid and hybrid_settings["semantic_model_name"] != SEMANTIC_MODEL_NAME:
            parser.error("The saved hybrid model does not match. Run python evaluate.py --tune-hybrid.")
        semantic_document_index = SemanticDocumentIndex(documents_by_id)
        semantic_summary, semantic_per_claim_results = calculate_retrieval_metrics(semantic_document_index, evaluation_claims, "semantic", {})

        report["semantic_model_name"] = SEMANTIC_MODEL_NAME
        report["document_retrieval"]["semantic"] = semantic_summary
        report["retrieval_per_claim"]["semantic"] = semantic_per_claim_results

        print("semantic", f"{semantic_summary['ndcg_at_10']:.4f}", f"{semantic_summary['recall_at_10']:.4f}", semantic_summary["evaluated_claim_count"], semantic_summary["skipped_claim_count"])

        if arguments.include_hybrid:
            hybrid_summary, hybrid_per_claim_results = calculate_retrieval_metrics(document_index, evaluation_claims, "hybrid", hybrid_settings, semantic_document_index=semantic_document_index)
            report["hybrid_settings"] = hybrid_settings
            report["document_retrieval"]["hybrid"] = hybrid_summary
            report["retrieval_per_claim"]["hybrid"] = hybrid_per_claim_results
            print("hybrid", f"{hybrid_summary['ndcg_at_10']:.4f}", f"{hybrid_summary['recall_at_10']:.4f}", hybrid_summary["evaluated_claim_count"], hybrid_summary["skipped_claim_count"])

    features, labels = sentence_selector.create_labeled_examples(evaluation_claims)
    report["sentence_selection"] = {}
    print(f"Sentence component: {len(labels):,} sentences in supplied cited abstracts; {int(labels.sum())} annotated positives")
    print("method", "precision", "recall", "F1")
    for method in ["tfidf", "logistic"]:
        scores = score_sentence_features(sentence_selector, features, method)
        metrics = calculate_sentence_metrics(labels, scores, project_settings[method])
        report["sentence_selection"][method] = metrics
        print(method, f"{metrics['precision']:.4f}", f"{metrics['recall']:.4f}", f"{metrics['f1']:.4f}")

    if arguments.include_hybrid:
        report_path = RESULTS_DIRECTORY / "evaluation-hybrid.json"
    elif arguments.include_semantic:
        report_path = RESULTS_DIRECTORY / "evaluation-semantic.json"
    else:
        report_path = RESULTS_DIRECTORY / "evaluation.json"
    write_json_file(report_path, report)
    print(f"Saved evaluation: {report_path}")


if __name__ == "__main__":
    main()
