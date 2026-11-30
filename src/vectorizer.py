"""Custom NumPy TF-IDF Vectorizer supporting unigrams, bigrams, and JSON serialization."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from src.preprocessing import extract_ngrams, preprocess_text


class TfidfVectorizer:
    """TF-IDF vectorizer with sublinear TF, smooth IDF, and L2 normalization."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_features: int = 3500,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float64)
        self.feature_names_: list[str] = []

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        n_docs = len(documents)
        df_counts: Counter[str] = Counter()
        total_tf: Counter[str] = Counter()

        for doc in documents:
            tokens = preprocess_text(doc)
            terms = extract_ngrams(tokens, self.ngram_range)
            total_tf.update(terms)
            df_counts.update(set(terms))

        candidates = [
            term for term, df in df_counts.items() if df >= self.min_df
        ]
        # Rank by corpus frequency + document frequency, keep deterministic order
        candidates.sort(key=lambda t: (-df_counts[t], -total_tf[t], t))
        if self.max_features:
            candidates = candidates[: self.max_features]

        self.feature_names_ = candidates
        self.vocab_ = {term: idx for idx, term in enumerate(candidates)}
        idf_vals = [
            math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0
            for term in candidates
        ]
        self.idf_ = np.array(idf_vals, dtype=np.float64)
        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        n_docs = len(documents)
        n_feats = len(self.vocab_)
        mat = np.zeros((n_docs, n_feats), dtype=np.float64)

        for row_idx, doc in enumerate(documents):
            tokens = preprocess_text(doc)
            terms = extract_ngrams(tokens, self.ngram_range)
            counts = Counter(t for t in terms if t in self.vocab_)
            if not counts:
                continue
            for term, tf in counts.items():
                col_idx = self.vocab_[term]
                sublinear_tf = 1.0 + math.log(tf)
                mat[row_idx, col_idx] = sublinear_tf * self.idf_[col_idx]

            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0:
                mat[row_idx] /= norm
        return mat

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        self.fit(documents)
        return self.transform(documents)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ngram_range": list(self.ngram_range),
            "min_df": self.min_df,
            "max_features": self.max_features,
            "feature_names": self.feature_names_,
            "idf": self.idf_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TfidfVectorizer":
        vec = cls(
            ngram_range=tuple(data["ngram_range"]),
            min_df=int(data["min_df"]),
            max_features=int(data["max_features"]),
        )
        vec.feature_names_ = list(data["feature_names"])
        vec.vocab_ = {t: i for i, t in enumerate(vec.feature_names_)}
        vec.idf_ = np.array(data["idf"], dtype=np.float64)
        return vec
