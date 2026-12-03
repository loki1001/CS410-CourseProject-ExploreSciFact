"""Load SciFact records and prepare fitting, tuning, and evaluation claims."""

import json
import random

from download_data import SCIFACT_DATA_DIRECTORY


SCIFACT_TRAINING_CLAIMS_PATH = (
    SCIFACT_DATA_DIRECTORY / "claims_train.jsonl"
)
SCIFACT_DEVELOPMENT_CLAIMS_PATH = (
    SCIFACT_DATA_DIRECTORY / "claims_dev.jsonl"
)
SPLIT_RANDOM_SEED = 410


def load_jsonl_file(file_path):
    """Read each JSON line as a Python dictionary."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing data file: {file_path}. Run python download_data.py first.")

    records = []
    with file_path.open(encoding="utf-8") as data_file:
        for line in data_file:
            record = json.loads(line)
            records.append(record)

    return records


def load_corpus():
    """Return the original paper records indexed by integer document ID."""
    documents = load_jsonl_file(SCIFACT_DATA_DIRECTORY / "corpus.jsonl")

    documents_by_id = {}

    for document in documents:
        document_id = document["doc_id"]
        documents_by_id[document_id] = document

    return documents_by_id


def get_cited_document_ids(claims):
    """Collect the paper IDs cited by a collection of claims."""
    cited_document_ids = set()

    for claim in claims:
        for document_id in claim["cited_doc_ids"]:
            cited_document_ids.add(document_id)

    return cited_document_ids


def get_evidence_sentence_indices(claim, document_id):
    """Return the sentence indices in any annotated rationale for this paper."""
    rationales = claim["evidence"].get(str(document_id), [])
    evidence_sentence_indices = set()

    for rationale in rationales:
        for sentence_index in rationale["sentences"]:
            evidence_sentence_indices.add(sentence_index)

    return evidence_sentence_indices


def create_claim_splits():
    """Reproduce the reference split while keeping cited papers disjoint."""
    original_training_claims = load_jsonl_file(SCIFACT_TRAINING_CLAIMS_PATH)
    original_development_claims = load_jsonl_file(SCIFACT_DEVELOPMENT_CLAIMS_PATH)
    evaluation_claims = original_development_claims
    evaluation_document_ids = get_cited_document_ids(evaluation_claims)

    # Claims about evaluation papers cannot supply fitting or tuning examples.
    eligible_claims = []
    for claim in original_training_claims:
        if evaluation_document_ids.isdisjoint(claim["cited_doc_ids"]):
            eligible_claims.append(claim)

    eligible_document_ids = sorted(get_cited_document_ids(eligible_claims))
    random.Random(SPLIT_RANDOM_SEED).shuffle(eligible_document_ids)
    tuning_document_count = len(eligible_document_ids) // 5
    tuning_document_ids = set(eligible_document_ids[:tuning_document_count])

    fitting_claims = []
    tuning_claims = []
    for claim in eligible_claims:
        claim_document_ids = set(claim["cited_doc_ids"])
        if claim_document_ids.isdisjoint(tuning_document_ids):
            fitting_claims.append(claim)
        elif claim_document_ids.issubset(tuning_document_ids):
            tuning_claims.append(claim)
        # Claims spanning both paper groups are left out of these two splits.

    return fitting_claims, tuning_claims, evaluation_claims


def main():
    documents_by_id = load_corpus()
    original_training_claims = load_jsonl_file(SCIFACT_TRAINING_CLAIMS_PATH)
    fitting_claims, tuning_claims, evaluation_claims = create_claim_splits()
    excluded_count = len(original_training_claims) - len(fitting_claims) - len(tuning_claims)

    print(f"Research abstracts: {len(documents_by_id):,}")
    print(f"Original training claims: {len(original_training_claims):,}")
    print(f"Fitting claims: {len(fitting_claims):,}")
    print(f"Tuning claims: {len(tuning_claims):,}")
    print(f"Final evaluation claims (original dev): {len(evaluation_claims):,}")
    print(f"Original training claims set aside: {excluded_count:,}")
    print(f"Split random seed: {SPLIT_RANDOM_SEED}")


if __name__ == "__main__":
    main()
