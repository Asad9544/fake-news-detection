"""Pure-NumPy Logistic Regression and Multinomial Naive Bayes classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class LogisticRegressionClassifier:
    """L2-regularized binary Logistic Regression trained with Adam optimizer.

    Label convention: 1 = Fake, 0 = Real.
    """

    def __init__(self, lr: float = 0.08, epochs: int = 450, l2: float = 1e-3) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights_: np.ndarray = np.array([], dtype=np.float64)
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionClassifier":
        n_samples, n_features = X.shape
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0

        m_w = np.zeros_like(self.weights_)
        v_w = np.zeros_like(self.weights_)
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.epochs + 1):
            logits = X @ self.weights_ + self.bias_
            preds = sigmoid(logits)
            err = preds - y

            grad_w = (X.T @ err) / n_samples + self.l2 * self.weights_
            grad_b = float(np.mean(err))

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w ** 2)
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b ** 2)

            m_w_hat = m_w / (1 - beta1 ** step)
            v_w_hat = v_w / (1 - beta2 ** step)
            m_b_hat = m_b / (1 - beta1 ** step)
            v_b_hat = v_b / (1 - beta2 ** step)

            self.weights_ -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            self.bias_ -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return array of shape (n_samples, 2) with [P(Real), P(Fake)]."""
        p_fake = sigmoid(X @ self.weights_ + self.bias_)
        p_real = 1.0 - p_fake
        return np.column_stack([p_real, p_fake])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "l2": self.l2,
            "weights": self.weights_.tolist(),
            "bias": float(self.bias_),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LogisticRegressionClassifier":
        clf = cls(lr=float(data["lr"]), epochs=int(data["epochs"]), l2=float(data["l2"]))
        clf.weights_ = np.array(data["weights"], dtype=np.float64)
        clf.bias_ = float(data["bias"])
        return clf


class MultinomialNBClassifier:
    """Laplace-smoothed Multinomial Naive Bayes for TF-IDF text features."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.class_log_prior_: np.ndarray = np.zeros(2, dtype=np.float64)
        self.feature_log_prob_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNBClassifier":
        n_samples, n_features = X.shape
        class_counts = np.array([np.sum(y == 0), np.sum(y == 1)], dtype=np.float64)
        self.class_log_prior_ = np.log(class_counts / n_samples)

        feature_counts = np.zeros((2, n_features), dtype=np.float64)
        for c in (0, 1):
            feature_counts[c] = np.sum(X[y == c], axis=0)

        smoothed = feature_counts + self.alpha
        totals = np.sum(smoothed, axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed / totals)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = X @ self.feature_log_prob_.T + self.class_log_prior_
        max_jll = np.max(jll, axis=1, keepdims=True)
        exp_jll = np.exp(jll - max_jll)
        return exp_jll / np.sum(exp_jll, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "class_log_prior": self.class_log_prior_.tolist(),
            "feature_log_prob": self.feature_log_prob_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MultinomialNBClassifier":
        clf = cls(alpha=float(data["alpha"]))
        clf.class_log_prior_ = np.array(data["class_log_prior"], dtype=np.float64)
        clf.feature_log_prob_ = np.array(data["feature_log_prob"], dtype=np.float64)
        return clf
