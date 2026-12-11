"""Shared custom scikit-learn feature transformers for VaultMind AI models."""
from __future__ import annotations

import math
import re
from typing import Iterable, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

RISKY_TLDS = (".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".click", ".icu", ".vip", ".buzz", ".work")
URGENCY_TERMS = (
    "urgent", "immediately", "verify", "kyc", "suspended", "blocked", "expire",
    "otp", "pin", "cvv", "claim", "reward", "lottery", "refund", "click here",
    "update pan", "bank account", "prize", "won", "cashback", "limited time",
)
URL_RE = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.IGNORECASE)
IP_HOST_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


class SecurityFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts structural cybersecurity signals from URLs, SMS, and text snippets."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows: List[List[float]] = []
        for raw in X:
            text = str(raw or "")
            lower = text.lower()
            urls = URL_RE.findall(text)
            has_url = float(len(urls) > 0)
            has_ip_url = float(bool(IP_HOST_RE.search(text)))
            has_punycode = float("xn--" in lower)
            risky_tld = float(any(tld in lower for tld in RISKY_TLDS))
            has_at_in_url = float(any("@" in u for u in urls))
            has_http_only = float(any(u.lower().startswith("http://") for u in urls))
            urgency_hits = float(sum(1 for term in URGENCY_TERMS if term in lower))
            digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
            hyphen_count = float(sum(u.count("-") for u in urls))
            exclam_count = float(text.count("!"))
            entropy = _shannon_entropy(urls[0]) if urls else _shannon_entropy(text[:80])
            rows.append([
                has_url,
                has_ip_url,
                has_punycode,
                risky_tld,
                has_at_in_url,
                has_http_only,
                urgency_hits,
                digit_ratio,
                hyphen_count,
                exclam_count,
                entropy,
            ])
        return np.asarray(rows, dtype=np.float64)
