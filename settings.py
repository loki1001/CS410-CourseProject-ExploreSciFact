"""Share tuning candidates and load saved retrieval and sentence settings."""

import json
import math

from download_data import PROJECT_DIRECTORY


SETTINGS_PATH = PROJECT_DIRECTORY / "settings.json"

BM25_K1_VALUES = [
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5,
    2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0,
]
BM25_B_VALUES = [
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3,
    0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
    0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
]


def validate_settings(project_settings):
    """Require the four method settings and their valid numeric ranges."""
    try:
        values = {
            "k1": project_settings["bm25"]["k1"],
            "b": project_settings["bm25"]["b"],
            "mu": project_settings["dirichlet"]["mu"],
            "tfidf": project_settings["tfidf"],
            "logistic": project_settings["logistic"],
        }
    except (KeyError, TypeError) as error:
        raise ValueError("Settings must contain bm25 k1/b, dirichlet mu, tfidf, and logistic.") from error

    for name, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Setting {name} must be a finite number.")

    if values["k1"] < 0:
        raise ValueError("BM25 k1 must be at least zero.")
    if not 0 <= values["b"] <= 1:
        raise ValueError("BM25 b must be between zero and one.")
    if values["mu"] <= 0:
        raise ValueError("Dirichlet mu must be greater than zero.")
    for method in ["tfidf", "logistic"]:
        if not 0 <= values[method] <= 1:
            raise ValueError(f"The {method} threshold must be between zero and one.")


def load_settings(settings_path=SETTINGS_PATH):
    """Read the base retrieval and sentence settings."""
    with settings_path.open(encoding="utf-8") as settings_file:
        project_settings = json.load(settings_file)

    validate_settings(project_settings)
    return {
        "bm25": project_settings["bm25"],
        "dirichlet": project_settings["dirichlet"],
        "tfidf": project_settings["tfidf"],
        "logistic": project_settings["logistic"],
    }


def save_settings(updated_settings, settings_path=SETTINGS_PATH):
    """Save selected settings while preserving the other sections."""
    project_settings = {}

    if settings_path.is_file():
        with settings_path.open(encoding="utf-8") as settings_file:
            project_settings = json.load(settings_file)

    project_settings.update(updated_settings)

    temporary_path = settings_path.with_suffix(settings_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(project_settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_path.replace(settings_path)


def load_hybrid_settings(settings_path=SETTINGS_PATH):
    """Read the saved BM25, fusion, and model settings for hybrid retrieval."""
    with settings_path.open(encoding="utf-8") as settings_file:
        project_settings = json.load(settings_file)
    try:
        hybrid_settings = project_settings["hybrid"]
        k1 = hybrid_settings["bm25"]["k1"]
        b = hybrid_settings["bm25"]["b"]
        candidate_depth = hybrid_settings["candidate_depth"]
        rrf_constant = hybrid_settings["rrf_constant"]
        semantic_model_name = hybrid_settings["semantic_model_name"]
    except (KeyError, TypeError) as error:
        raise ValueError("Hybrid settings must contain bm25 k1/b, candidate_depth, rrf_constant, and semantic_model_name.") from error

    for value in [k1, b, rrf_constant]:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Hybrid retrieval parameters must be finite numbers.")
    if k1 < 0 or not 0 <= b <= 1 or rrf_constant < 0:
        raise ValueError("Hybrid retrieval requires k1 >= 0, b between zero and one, and rrf_constant >= 0.")
    if type(candidate_depth) is not int or candidate_depth < 1:
        raise ValueError("The hybrid candidate depth must be a positive integer.")
    if not isinstance(semantic_model_name, str) or not semantic_model_name:
        raise ValueError("Hybrid settings require a semantic model name.")
    return hybrid_settings
