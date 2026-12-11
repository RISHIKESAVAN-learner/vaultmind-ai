"""Cybersecurity Guardrail: PII & Secret Redaction + ML Phishing/Scam Detection."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple

from backend.ml_features import RISKY_TLDS, URGENCY_TERMS, URL_RE


def _luhn_valid(number_str: str) -> bool:
    digits = [int(c) for c in number_str if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


PII_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|xoxb-[0-9A-Za-z-]{16,})\b")),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.IGNORECASE)),
    ("PASSWORD_SECRET", re.compile(r"(?i)\b(?:password|passwd|pwd|api_secret|client_secret|secret_key)\s*[:=]\s*[^\s,;\"']{4,}")),
    ("PAN_CARD", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}\b|\b[2-9]\d{11}\b")),
    ("UPI_ID", re.compile(r"\b[a-zA-Z0-9._-]{3,}@(?:okaxis|okicici|oksbi|okhdfcbank|ybl|paytm|ibl|axl|upi)\b", re.IGNORECASE)),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE_IN", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
]

CARD_CANDIDATE_RE = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{1,4}\b")


@dataclass
class SecurityReport:
    redacted_text: str
    pii_count: int
    pii_types: List[str] = field(default_factory=list)
    findings: List[Dict[str, str]] = field(default_factory=list)
    risk_label: str = "safe"
    risk_score: float = 0.0
    risk_reasons: List[str] = field(default_factory=list)
    recommended_route: str = "local_ollama"

    def to_dict(self) -> Dict[str, object]:
        return {
            "redacted_text": self.redacted_text,
            "pii_count": self.pii_count,
            "pii_types": self.pii_types,
            "findings": self.findings,
            "risk_label": self.risk_label,
            "risk_score": round(self.risk_score, 4),
            "risk_reasons": self.risk_reasons,
            "recommended_route": self.recommended_route,
        }


def redact_pii(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Redact sensitive PII, secrets, credentials, and valid Luhn payment cards."""
    masked = text
    findings: List[Dict[str, str]] = []
    counters: Dict[str, int] = {}

    # Check payment card candidates via Luhn first so they aren't misclassified as Aadhaar
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _luhn_valid(raw):
            counters["CARD_NUMBER"] = counters.get("CARD_NUMBER", 0) + 1
            tag = f"[REDACTED_CARD_{counters['CARD_NUMBER']}]"
            findings.append({"type": "CARD_NUMBER", "preview": f"****{raw[-4:]}", "replacement": tag})
            return tag
        return raw

    masked = CARD_CANDIDATE_RE.sub(_replace_card, masked)

    for label, pattern in PII_PATTERNS:
        def _sub(match: re.Match[str], lbl: str = label) -> str:
            val = match.group(0)
            counters[lbl] = counters.get(lbl, 0) + 1
            tag = f"[REDACTED_{lbl}_{counters[lbl]}]"
            preview = val[:3] + "***" + val[-2:] if len(val) > 6 else "***"
            findings.append({"type": lbl, "preview": preview, "replacement": tag})
            return tag

        masked = pattern.sub(_sub, masked)

    return masked, findings


def analyze_risk_reasons(text: str) -> List[str]:
    lower = text.lower()
    reasons: List[str] = []
    urls = URL_RE.findall(text)
    if urls:
        if any(u.lower().startswith("http://") for u in urls):
            reasons.append("Unencrypted HTTP link detected")
        if any(tld in lower for tld in RISKY_TLDS):
            reasons.append("High-risk disposable/abused TLD detected")
        if "xn--" in lower:
            reasons.append("Punycode/homograph domain pattern (xn--)")
        if re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", text):
            reasons.append("Direct IP-address URL instead of verified domain")
        if any("@" in u for u in urls):
            reasons.append("Credential-spoofing '@' symbol inside URL")
    hits = [t for t in URGENCY_TERMS if t in lower]
    if hits:
        reasons.append(f"Social-engineering / urgency cues: {', '.join(hits[:4])}")
    return reasons


def inspect_security(text: str, ml_hub=None) -> SecurityReport:
    """Run full PII redaction + ML phishing/scam scoring + privacy routing."""
    redacted, findings = redact_pii(text)
    pii_types = sorted({f["type"] for f in findings})
    risk_label = "safe"
    risk_score = 0.05
    reasons = analyze_risk_reasons(text)

    if ml_hub is not None:
        risk_label, risk_score = ml_hub.predict_risk(text)
    elif reasons:
        risk_score = min(0.95, 0.25 + 0.22 * len(reasons))
        risk_label = "phishing_scam" if risk_score >= 0.5 else "safe"

    if findings:
        route = "local_ollama_redacted_only"
    elif risk_label == "phishing_scam":
        route = "local_security_sandbox"
    else:
        route = "local_ollama"

    return SecurityReport(
        redacted_text=redacted,
        pii_count=len(findings),
        pii_types=pii_types,
        findings=findings,
        risk_label=risk_label,
        risk_score=risk_score,
        risk_reasons=reasons,
        recommended_route=route,
    )
