"""Local intent model (see assistant_model/model.py and docs/INTENT_MODEL.md)."""

from .model import IntentModel, load_default, train, evaluate

__all__ = ["IntentModel", "load_default", "train", "evaluate"]
