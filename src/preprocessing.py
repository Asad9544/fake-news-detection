"""NLP text preprocessing: cleaning, tokenization, stopword removal, and lemmatization."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
    "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "may", "me", "might",
    "more", "most", "my", "no", "nor", "not", "now", "of", "on", "only", "or",
    "other", "our", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
}

IRREGULAR_LEMMAS = {
    "studies": "study",
    "stories": "story",
    "countries": "country",
    "agencies": "agency",
    "authorities": "authority",
    "policies": "policy",
    "cities": "city",
    "companies": "company",
    "universities": "university",
    "scientists": "scientist",
    "researchers": "researcher",
    "officials": "official",
    "reports": "report",
    "reported": "report",
    "reporting": "report",
    "claimed": "claim",
    "claiming": "claim",
    "claims": "claim",
    "confirmed": "confirm",
    "confirming": "confirm",
    "confirms": "confirm",
    "published": "publish",
    "publishing": "publish",
    "announced": "announce",
    "announcing": "announce",
    "reveals": "reveal",
    "revealed": "reveal",
    "proves": "prove",
    "proved": "prove",
    "doctors": "doctor",
    "cures": "cure",
    "cured": "cure",
    "millions": "million",
    "billions": "billion",
    "exposed": "expose",
    "exposes": "expose",
    "shocking": "shocking",
    "breaking": "breaking",
    "leaked": "leak",
    "banned": "ban",
    "governments": "government",
    "citizens": "citizen",
}


def lemmatize_token(token: str) -> str:
    """Lightweight deterministic rule-based lemmatizer for English news tokens."""
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(token) > 4 and token.endswith("ed"):
        stem = token[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ss", "us")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def preprocess_text(text: str) -> list[str]:
    """Normalize, clean, tokenize, remove stopwords, and lemmatize news text."""
    cleaned = text.lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    raw_tokens = cleaned.split()
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok.isdigit() or tok in STOPWORDS:
            continue
        lemma = lemmatize_token(tok)
        if lemma and lemma not in STOPWORDS and len(lemma) > 1:
            tokens.append(lemma)
    return tokens


def extract_ngrams(tokens: list[str], ngram_range: tuple[int, int] = (1, 2)) -> list[str]:
    """Build unigram and bigram term list from preprocessed tokens."""
    terms: list[str] = []
    min_n, max_n = ngram_range
    for n in range(min_n, max_n + 1):
        if n == 1:
            terms.extend(tokens)
        elif len(tokens) >= n:
            for i in range(len(tokens) - n + 1):
                terms.append(" ".join(tokens[i : i + n]))
    return terms
