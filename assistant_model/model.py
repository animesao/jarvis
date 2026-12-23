"""Local intent model: TF-IDF class centroids with cosine similarity.

Pure standard library (no scikit-learn dependency). The model is trained
from :mod:`assistant_model.dataset` by ``python -m assistant_model.train``
and shipped as ``assistant_model/model.json``. It classifies short
commands into a fixed intent vocabulary; a query with no known features
(or a similarity below the threshold) returns ``None`` so the caller
falls back to the native brain (or fails closed) instead of guessing.

This is a small intent classifier, not a language model: it does not
generate text and does not replace ``neural_runtime``. Measured
held-out accuracy on the shipped dataset is recorded in the artifact
metrics (``train`` prints it; currently ~0.89).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

FORMAT = "jarvis-intent-centroid-v2"
DEFAULT_THRESHOLD = 0.10

# Only function words that carry no intent signal. Pronouns and
# interrogatives (кто, что, ты, who, what) are kept on purpose: they
# distinguish "who are you" from "who created you".
_STOPWORDS = frozenset(
    """
    а и в на не как бы это из за с у до к о по для то же чем
    the a an and or of to in on for with is are was were be been
    do does did can please give tell
    """.split()
)

_TOKEN_RE = re.compile(r"[0-9]+|[a-zа-яё]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, fold ё→е and accents, map numbers to ``num``, drop stopwords."""
    text = unicodedata.normalize("NFKD", text.lower().replace("ё", "е"))
    text = "".join(char for char in text if not unicodedata.combining(char))
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        if raw.isdigit():
            tokens.append("num")
        elif raw not in _STOPWORDS:
            tokens.append(raw)
    return tokens


def featurize(text: str) -> Counter[str]:
    """Unigrams plus adjacent bigrams (``w1_w2``) as a count vector."""
    tokens = tokenize(text)
    features: Counter[str] = Counter(tokens)
    for first, second in zip(tokens, tokens[1:]):
        features[f"{first}_{second}"] += 1
    return features


def _tfidf(features: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    """Sublinear TF-IDF, L2-normalised; unknown features are dropped."""
    vector: dict[str, float] = {}
    for feature, count in features.items():
        weight = idf.get(feature)
        if weight is not None:
            vector[feature] = (1.0 + math.log(count)) * weight
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if not norm:
        return {}
    return {feature: value / norm for feature, value in vector.items()}


class IntentModel:
    def __init__(
        self,
        idf: dict[str, float],
        centroids: dict[str, dict[str, float]],
        *,
        threshold: float = DEFAULT_THRESHOLD,
        metrics: dict | None = None,
    ) -> None:
        self.idf = idf
        self.centroids = centroids
        self.threshold = threshold
        self.metrics = metrics or {}

    @property
    def intents(self) -> list[str]:
        return sorted(self.centroids)

    @property
    def vocab(self) -> list[str]:
        return sorted(self.idf)

    def scores(self, text: str) -> dict[str, float]:
        """Cosine similarity against every class centroid."""
        vector = _tfidf(featurize(text), self.idf)
        if not vector:
            return {}
        return {
            intent: sum(vector.get(feature, 0.0) * weight for feature, weight in centroid.items())
            for intent, centroid in self.centroids.items()
        }

    def predict(self, text: str) -> tuple[str, float] | None:
        """Return ``(intent, confidence)`` or ``None`` below the threshold."""
        if not isinstance(text, str) or not text.strip():
            return None
        scores = self.scores(text)
        if not scores:
            return None
        best_intent = max(scores, key=scores.get)
        if scores[best_intent] < self.threshold:
            return None
        return best_intent, scores[best_intent]

    def to_json(self) -> dict:
        return {
            "format": FORMAT,
            "threshold": self.threshold,
            "idf": self.idf,
            "centroids": self.centroids,
            "metrics": self.metrics,
        }

    @classmethod
    def from_json(cls, data: dict) -> "IntentModel":
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(
                f"unsupported intent model artifact: {data.get('format') if isinstance(data, dict) else type(data)}"
            )
        return cls(
            idf={str(k): float(v) for k, v in data["idf"].items()},
            centroids={
                str(intent): {str(feature): float(weight) for feature, weight in centroid.items()}
                for intent, centroid in data["centroids"].items()
            },
            threshold=float(data.get("threshold", DEFAULT_THRESHOLD)),
            metrics=data.get("metrics") or {},
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_json(), ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "IntentModel":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def train(dataset: list[tuple[str, str]]) -> IntentModel:
    """Build TF-IDF centroids from ``(text, intent)`` pairs."""
    if not dataset:
        raise ValueError("cannot train an intent model on an empty dataset")
    document_frequency: Counter[str] = Counter()
    for text, _intent in dataset:
        for feature in featurize(text):
            document_frequency[feature] += 1
    idf = {
        feature: math.log((len(dataset) + 1) / (count + 1)) + 1.0
        for feature, count in document_frequency.items()
    }
    sums: dict[str, Counter[str]] = {}
    for text, intent in dataset:
        sums.setdefault(intent, Counter()).update(
            {feature: (1.0 + math.log(count)) * idf[feature] for feature, count in featurize(text).items()}
        )
    centroids: dict[str, dict[str, float]] = {}
    for intent, total in sums.items():
        norm = math.sqrt(sum(value * value for value in total.values()))
        centroids[intent] = (
            {feature: value / norm for feature, value in total.items()} if norm else {}
        )
    return IntentModel(idf=idf, centroids=centroids)


def evaluate(model: IntentModel, dataset: list[tuple[str, str]]) -> dict:
    """Held-out accuracy of ``predict`` (including threshold rejections)."""
    correct = 0
    for text, expected in dataset:
        prediction = model.predict(text)
        if prediction is not None and prediction[0] == expected:
            correct += 1
    return {
        "examples": len(dataset),
        "correct": correct,
        "accuracy": round(correct / len(dataset), 4) if dataset else 0.0,
    }


_DEFAULT_PATH = Path(__file__).resolve().parent / "model.json"
_cached: IntentModel | None = None


def load_default(path: str | Path | None = None) -> IntentModel | None:
    """Load the shipped model once; return ``None`` if it is unavailable."""
    global _cached
    if path is None and _cached is not None:
        return _cached
    try:
        model = IntentModel.load(path or _DEFAULT_PATH)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    if path is None:
        _cached = model
    return model
