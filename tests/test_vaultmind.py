"""Comprehensive unit & integration test suite for VaultMind AI."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from backend import database as db
from backend.guardrails import inspect_security, redact_pii
from backend.main import app
from backend.ml_hub import MLHub


@pytest.fixture()
def client(tmp_path: Path):
    test_db = tmp_path / "test_vaultmind.db"
    db.set_db_path(test_db)
    db.init_db()
    with TestClient(app) as c:
        yield c


def test_pii_redaction_and_phishing_detection():
    ml = MLHub()
    sample = (
        "URGENT: Send PAN ABCDE1234F, Aadhaar 4912 8831 7720, and key sk-live1234567890abcdef12 "
        "to http://sbi-kyc-update.xyz/verify-now immediately!"
    )
    masked, findings = redact_pii(sample)
    assert "ABCDE1234F" not in masked
    assert "4912 8831 7720" not in masked
    assert "sk-live1234567890abcdef12" not in masked
    assert len(findings) >= 3

    report = inspect_security(sample, ml)
    assert report.risk_label == "phishing_scam"
    assert report.risk_score >= 0.5
    assert report.recommended_route == "local_ollama_redacted_only"


def test_ml_classifiers_predictions():
    ml = MLHub()
    intent, conf, _ = ml.predict_intent("How much did I spend on food this week?")
    assert intent == "expense_query"
    assert conf > 0.4

    cat, cat_conf = ml.classify_expense("Paid Rs 280 for Swiggy biryani dinner")
    assert cat == "Food & Dining"
    assert cat_conf > 0.4

    risk_lbl, risk_prob = ml.predict_risk("https://docs.python.org/3/library/json.html")
    assert risk_lbl == "safe"
    assert risk_prob < 0.5


def test_end_to_end_api_workflow(client: TestClient):
    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # 2. Seed demo workspace
    r = client.post("/api/demo/seed")
    assert r.status_code == 200
    assert len(r.json()["documents"]) == 3

    # 3. Upload a multi-page PDF
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(50, 720, "Computer Networks: TCP uses a three-way handshake SYN, SYN-ACK, ACK.")
    c.showPage()
    c.drawString(50, 720, "Page 2: DNS translates domain names like example.com into IP addresses.")
    c.save()

    r = client.post(
        "/api/ingest/file",
        files={"file": ("CN_Notes.pdf", buf.getvalue(), "application/pdf")},
        data={"auto_parse_receipt": "false"},
    )
    assert r.status_code == 200
    assert r.json()["page_count"] == 2

    # 4. Ask Hybrid RAG (deterministic local mode so test never depends on external daemon)
    r = client.post("/api/copilot/chat", json={"query": "How does TCP three-way handshake work?", "use_ollama": False})
    assert r.status_code == 200
    body = r.json()
    assert len(body["citations"]) >= 1
    assert any("CN_Notes.pdf" in cit["doc_title"] for cit in body["citations"])

    # 5. Expense add + query + CSV export
    r = client.post("/api/copilot/chat", json={"query": "Spent 150 on Uber auto ride", "use_ollama": False})
    assert r.status_code == 200
    assert r.json()["intent"] == "expense_add"

    r = client.get("/api/expenses/export.csv")
    assert r.status_code == 200
    assert "Merchant" in r.text

    # 6. Reminder creation & completion
    r = client.post("/api/copilot/chat", json={"query": "Remind me to practice SQL tomorrow at 6 PM", "use_ollama": False})
    assert r.status_code == 200
    assert r.json()["intent"] == "reminder_add"
    rem_id = r.json()["action_taken"]["id"]

    r = client.patch(f"/api/reminders/{rem_id}", json={"status": "done"})
    assert r.status_code == 200
    assert r.json()["status"] == "done"

    # 7. SM-2 Flashcard review
    cards = client.get("/api/flashcards?due_only=true").json()["flashcards"]
    assert len(cards) >= 1
    rev = client.post(f"/api/flashcards/{cards[0]['id']}/review", json={"quality": 5})
    assert rev.status_code == 200
    assert rev.json()["flashcard"]["interval_days"] >= 1

    # 8. SSRF & Phishing URL block
    r = client.post("/api/ingest/url", json={"url": "http://127.0.0.1:8000/api/health"})
    assert r.status_code == 400

    r = client.post("/api/ingest/url", json={"url": "http://paytm-kyc-update.xyz/verify-now"})
    assert r.status_code == 403

    # 9. Benchmarks endpoint
    r = client.get("/api/benchmarks")
    assert r.status_code == 200
    assert "intent_router" in r.json()["ml_models"]
    assert r.json()["rag_evaluation"]["recall_at_1"] >= 0.75
