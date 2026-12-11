"""Model Hub for loading and running VaultMind AI's trained local ML classifiers."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"


class MLHub:
    """Thread-safe holder for trained intent, expense, and phishing risk models."""

    def __init__(self) -> None:
        self.intent_model = None
        self.expense_model = None
        self.risk_model = None
        self.metrics: Dict[str, Any] = {}
        self.ensure_loaded()

    def ensure_loaded(self) -> None:
        intent_path = ARTIFACTS_DIR / "intent_router.joblib"
        expense_path = ARTIFACTS_DIR / "expense_classifier.joblib"
        risk_path = ARTIFACTS_DIR / "risk_classifier.joblib"
        metrics_path = ARTIFACTS_DIR / "training_metrics.json"

        if not (intent_path.exists() and expense_path.exists() and risk_path.exists()):
            from ml.train_models import train_and_save_all

            self.metrics = train_and_save_all()

        self.intent_model = joblib.load(intent_path)
        self.expense_model = joblib.load(expense_path)
        self.risk_model = joblib.load(risk_path)

        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    def predict_intent(self, text: str) -> Tuple[str, float, float]:
        t0 = time.perf_counter()
        probs = self.intent_model.predict_proba([text])[0]
        idx = int(probs.argmax())
        label = str(self.intent_model.classes_[idx])
        conf = float(probs[idx])
        ms = (time.perf_counter() - t0) * 1000.0
        return label, round(conf, 4), round(ms, 3)

    def classify_expense(self, text: str) -> Tuple[str, float]:
        probs = self.expense_model.predict_proba([text])[0]
        idx = int(probs.argmax())
        label = str(self.expense_model.classes_[idx])
        conf = float(probs[idx])
        return label, round(conf, 4)

    def predict_risk(self, text: str) -> Tuple[str, float]:
        probs = self.risk_model.predict_proba([text])[0]
        classes = list(self.risk_model.classes_)
        if "phishing_scam" in classes:
            phish_idx = classes.index("phishing_scam")
            phish_prob = float(probs[phish_idx])
        else:
            phish_prob = 0.0
        label = "phishing_scam" if phish_prob >= 0.5 else "safe"
        return label, round(phish_prob, 4)

    def retrain(self) -> Dict[str, Any]:
        from ml.train_models import train_and_save_all

        self.metrics = train_and_save_all()
        self.ensure_loaded()
        return self.metrics
