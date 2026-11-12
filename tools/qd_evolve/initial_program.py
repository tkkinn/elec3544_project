#!/usr/bin/env python3
"""Seed SPECs for the QD-Evolve search.

These seeds encode the manual modelling iterations 1-4 of the agentic
prediction study, so the evolutionary search starts from the human baseline
rather than from scratch:
  * iteration 1: random forest / HGB on structural+config+text statistics
  * iteration 2: HGB quantile on structural+text/meta+TF-IDF (best manual MAE)
  * iteration 4: random forest no-PCA variant (best manual MAE 1005 tokens)
  * linear/ridge and logistic baselines (course L5/L6 family)
  * an embedding-based variant to seed the 'embeddings' behaviour cell

The evaluator turns each seed into metrics; the search then mutates them.
"""
from __future__ import annotations

SEEDS = [
    {
        "name": "iter1_rf_structural_text",
        "rationale": "Iteration-1 baseline: random forest on structural, config and instruction-text statistics (course L5).",
        "features": {"groups": ["structural", "config", "text_stats"]},
        "reg": {"model": "random_forest", "target": "log1p",
                "params": {"n_estimators": 300, "min_samples_leaf": 3}},
        "clf": {"model": "random_forest", "calibrate": "none",
                "params": {"n_estimators": 300, "min_samples_leaf": 3,
                           "class_weight": "balanced"}},
    },
    {
        "name": "iter2_hgb_text_meta_tfidf",
        "rationale": "Iteration-2 best: HGB median-quantile regression and HGB failure classifier on structural + text/meta + TF-IDF/SVD features.",
        "features": {"groups": ["structural", "config", "text_stats", "meta", "tfidf"],
                     "tfidf": {"source": "instruction", "max_features": 20000,
                               "ngram_max": 2, "svd": 100}},
        "reg": {"model": "hgb_quantile", "target": "log1p",
                "params": {"max_iter": 500, "learning_rate": 0.05,
                           "max_leaf_nodes": 31, "l2_regularization": 1.0}},
        "clf": {"model": "hgb", "calibrate": "none",
                "params": {"max_iter": 400, "learning_rate": 0.06,
                           "max_leaf_nodes": 31}},
    },
    {
        "name": "iter4_rf_nopca",
        "rationale": "Iteration-4 best cost model: random forest on structural + text/meta + TF-IDF/SVD without PCA truncation.",
        "features": {"groups": ["structural", "config", "text_stats", "meta", "tfidf"],
                     "tfidf": {"source": "instruction", "max_features": 20000,
                               "ngram_max": 2, "svd": 100}},
        "reg": {"model": "random_forest", "target": "log1p",
                "params": {"n_estimators": 400, "min_samples_leaf": 2}},
        "clf": {"model": "hgb", "calibrate": "none",
                "params": {"max_iter": 400, "learning_rate": 0.06,
                           "max_leaf_nodes": 31}},
    },
    {
        "name": "course_ridge_logistic",
        "rationale": "Course L5/L6 baseline family: ridge regression and balanced logistic regression on structural/config/text features.",
        "features": {"groups": ["structural", "config", "text_stats"], "scale_num": True},
        "reg": {"model": "ridge", "target": "log1p", "params": {"alpha": 1.0}},
        "clf": {"model": "logistic", "calibrate": "none",
                "params": {"C": 1.0, "class_weight": "balanced"}},
    },
    {
        "name": "embedding_hgb",
        "rationale": "Embedding-augmented variant: prompt-embedding SVD components with gradient boosting, seeding the embeddings behaviour cell.",
        "features": {"groups": ["structural", "config", "meta", "embeddings"],
                     "embeddings": {"kind": "mean", "svd": 64}},
        "reg": {"model": "hgb_l2", "target": "log1p",
                "params": {"max_iter": 400, "learning_rate": 0.06,
                           "max_leaf_nodes": 31, "l2_regularization": 1.0}},
        "clf": {"model": "hgb", "calibrate": "none",
                "params": {"max_iter": 400, "learning_rate": 0.06,
                           "max_leaf_nodes": 31}},
    },
    {
        "name": "knn_logistic_tfidf",
        "rationale": "Diverse kernel/linear cell: scaled TF-IDF SVD features with KNN regression and logistic classification.",
        "features": {"groups": ["structural", "config", "text_stats", "tfidf"],
                     "scale_num": True,
                     "tfidf": {"source": "instruction", "max_features": 8000,
                               "ngram_max": 1, "svd": 48}},
        "reg": {"model": "knn", "target": "log1p",
                "params": {"n_neighbors": 25, "weights": "distance"}},
        "clf": {"model": "logistic", "calibrate": "none",
                "params": {"C": 0.5, "class_weight": "balanced"}},
    },
]


def main():
    import json
    print(json.dumps(SEEDS, indent=2))


if __name__ == "__main__":
    main()
