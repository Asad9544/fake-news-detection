"""Training, evaluation, chart generation, and explainable inference pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.classifiers import LogisticRegressionClassifier, MultinomialNBClassifier
from src.preprocessing import preprocess_text
from src.vectorizer import TfidfVectorizer


def load_dataset(csv_path: Path) -> tuple[list[str], np.ndarray, list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    texts: list[str] = []
    labels: list[int] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            texts.append(f"{row['title']}. {row['text']}")
            labels.append(1 if row["label"].strip().lower() == "fake" else 0)
    return texts, np.array(labels, dtype=int), rows


def stratified_split(
    X_idx: np.ndarray, y: np.ndarray, test_ratio: float = 0.25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in (0, 1):
        cls_indices = X_idx[y == cls].copy()
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_ratio)))
        test_idx.extend(cls_indices[:n_test].tolist())
        train_idx.extend(cls_indices[n_test:].tolist())
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(1, len(y_true))
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    return {
        "accuracy": round(acc * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": {"real": int(np.sum(y_true == 0)), "fake": int(np.sum(y_true == 1))},
    }


def cross_validate_lr(
    texts: list[str], y: np.ndarray, k_folds: int = 5, seed: int = 42
) -> float:
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds0 = np.array_split(idx0, k_folds)
    folds1 = np.array_split(idx1, k_folds)

    accs: list[float] = []
    for k in range(k_folds):
        test_idx = np.concatenate([folds0[k], folds1[k]])
        train_idx = np.setdiff1d(np.arange(len(texts)), test_idx)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)
        X_tr = vec.fit_transform([texts[i] for i in train_idx])
        X_te = vec.transform([texts[i] for i in test_idx])
        clf = LogisticRegressionClassifier(lr=0.08, epochs=400, l2=1e-3).fit(X_tr, y[train_idx])
        preds = clf.predict(X_te)
        accs.append(float(np.mean(preds == y[test_idx])))
    return round(float(np.mean(accs)) * 100.0, 2)


def generate_evaluation_charts(
    charts_dir: Path,
    lr_metrics: dict[str, Any],
    nb_metrics: dict[str, Any],
    top_fake_terms: list[dict[str, Any]],
    top_real_terms: list[dict[str, Any]],
) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "font.size": 10.5,
        }
    )

    # 1. Confusion Matrix
    cm = np.array(lr_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Real", "Predicted Fake"], fontweight="bold")
    ax.set_yticklabels(["Actual Real", "Actual Fake"], fontweight="bold")
    ax.set_title("Confusion Matrix — TF-IDF + Logistic Regression", fontweight="bold", pad=12)
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            color = "#F8FAFC" if val > cm.max() * 0.55 else "#0F172A"
            ax.text(c, r, str(val), ha="center", va="center", fontsize=16, fontweight="bold", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(charts_dir / "confusion_matrix.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Model Comparison Bar Chart
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    lr_vals = [lr_metrics["accuracy"], lr_metrics["precision"], lr_metrics["recall"], lr_metrics["f1_score"]]
    nb_vals = [nb_metrics["accuracy"], nb_metrics["precision"], nb_metrics["recall"], nb_metrics["f1_score"]]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    b1 = ax.bar(x - width / 2, lr_vals, width, label="TF-IDF + Logistic Regression", color="#38BDF8")
    b2 = ax.bar(x + width / 2, nb_vals, width, label="TF-IDF + Multinomial Naive Bayes", color="#A78BFA")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.8, color="#F8FAFC")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on Held-Out Test Set", fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(facecolor="#0F172A", edgecolor="#334155")
    plt.tight_layout()
    fig.savefig(charts_dir / "model_comparison.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Top Influential TF-IDF Terms
    terms = [t["term"] for t in top_real_terms[:6]][::-1] + [t["term"] for t in top_fake_terms[:6]]
    weights = [t["weight"] for t in top_real_terms[:6]][::-1] + [t["weight"] for t in top_fake_terms[:6]]
    colors = ["#34D399" if w < 0 else "#FB7185" for w in weights]

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=200)
    y_pos = np.arange(len(terms))
    ax.barh(y_pos, weights, color=colors, height=0.64)
    ax.axvline(0, color="#94A3B8", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(terms)
    ax.set_xlabel("Logistic Regression Weight  (− Real  |  + Fake)")
    ax.set_title("Top Influential TF-IDF Terms Learned by Classifier", fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(charts_dir / "top_tfidf_terms.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_save(project_root: Path) -> dict[str, Any]:
    csv_path = project_root / "data" / "fake_news_dataset.csv"
    texts, y, rows = load_dataset(csv_path)

    indices = np.arange(len(texts))
    train_idx, test_idx = stratified_split(indices, y, test_ratio=0.25, seed=42)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)
    X_train = vectorizer.fit_transform([texts[i] for i in train_idx])
    X_test = vectorizer.transform([texts[i] for i in test_idx])

    lr_clf = LogisticRegressionClassifier(lr=0.08, epochs=450, l2=1e-3).fit(X_train, y[train_idx])
    nb_clf = MultinomialNBClassifier(alpha=0.5).fit(X_train, y[train_idx])

    lr_preds = lr_clf.predict(X_test)
    nb_preds = nb_clf.predict(X_test)

    lr_metrics = compute_metrics(y[test_idx], lr_preds)
    nb_metrics = compute_metrics(y[test_idx], nb_preds)
    cv_acc = cross_validate_lr(texts, y, k_folds=5, seed=42)

    # Extract top influential TF-IDF features
    feat_names = vectorizer.feature_names_
    w = lr_clf.weights_
    fake_order = np.argsort(w)[::-1][:10]
    real_order = np.argsort(w)[:10]
    top_fake_terms = [{"term": feat_names[i], "weight": round(float(w[i]), 3)} for i in fake_order]
    top_real_terms = [{"term": feat_names[i], "weight": round(float(w[i]), 3)} for i in real_order]

    # Save bundle (refit on train split to preserve honest test evaluation)
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vectorizer.to_dict(),
        "logistic_regression": lr_clf.to_dict(),
        "multinomial_nb": nb_clf.to_dict(),
    }
    (models_dir / "model_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")

    metrics_payload = {
        "dataset": {
            "total_articles": len(texts),
            "train_articles": int(len(train_idx)),
            "test_articles": int(len(test_idx)),
            "real_count": int(np.sum(y == 0)),
            "fake_count": int(np.sum(y == 1)),
            "vocab_size": len(feat_names),
        },
        "logistic_regression": {**lr_metrics, "cv_5fold_accuracy": cv_acc},
        "multinomial_nb": nb_metrics,
        "top_fake_terms": top_fake_terms,
        "top_real_terms": top_real_terms,
    }
    (models_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    generate_evaluation_charts(
        project_root / "assets" / "charts",
        lr_metrics,
        nb_metrics,
        top_fake_terms,
        top_real_terms,
    )
    return metrics_payload


class FakeNewsDetector:
    """Loaded model inference engine with token-level TF-IDF explanation."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        bundle_path = project_root / "models" / "model_bundle.json"
        if not bundle_path.exists():
            train_and_save(project_root)
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer.from_dict(bundle["vectorizer"])
        self.lr_clf = LogisticRegressionClassifier.from_dict(bundle["logistic_regression"])
        self.nb_clf = MultinomialNBClassifier.from_dict(bundle["multinomial_nb"])

    def predict(self, title: str, text: str, model_name: str = "logistic_regression") -> dict[str, Any]:
        combined = f"{title.strip()}. {text.strip()}".strip(". ")
        tokens = preprocess_text(combined)
        X = self.vectorizer.transform([combined])

        if model_name == "multinomial_nb":
            probs = self.nb_clf.predict_proba(X)[0]
        else:
            probs = self.lr_clf.predict_proba(X)[0]

        real_prob = round(float(probs[0]) * 100.0, 2)
        fake_prob = round(float(probs[1]) * 100.0, 2)
        label = "Fake" if fake_prob >= 50.0 else "Real"
        confidence = max(real_prob, fake_prob)

        # Explain top contributing TF-IDF features using LR weights
        row = X[0]
        nonzero = np.where(row > 0)[0]
        contribs: list[dict[str, Any]] = []
        for idx in nonzero:
            score = float(row[idx] * self.lr_clf.weights_[idx])
            contribs.append(
                {
                    "term": self.vectorizer.feature_names_[idx],
                    "tfidf": round(float(row[idx]), 3),
                    "contribution": round(score, 4),
                    "direction": "Fake" if score > 0 else "Real",
                }
            )
        contribs.sort(key=lambda c: abs(c["contribution"]), reverse=True)

        return {
            "label": label,
            "confidence": round(confidence, 2),
            "real_probability": real_prob,
            "fake_probability": fake_prob,
            "model_used": "TF-IDF + Multinomial Naive Bayes" if model_name == "multinomial_nb" else "TF-IDF + Logistic Regression",
            "preprocessed_tokens": tokens[:25],
            "token_count": len(tokens),
            "top_signals": contribs[:8],
        }
