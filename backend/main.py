"""VaultMind AI FastAPI Backend — Multimodal Life & Study Copilot with Cybersecurity Guardrails."""
from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from backend import database as db
from backend.agent import CopilotAgent, generate_flashcards_from_chunks, parse_due_datetime
from backend.eval_rag import run_rag_evaluation
from backend.guardrails import inspect_security
from backend.ml_hub import ARTIFACTS_DIR, MLHub
from backend.ocr_engine import (
    _is_safe_public_url,
    chunk_text,
    extract_image_text,
    extract_pdf_pages,
    fetch_url_content,
    parse_receipt_details,
)
from backend.ollama_client import check_ollama_status
from backend.rag_engine import HybridRAGEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

ml_hub: Optional[MLHub] = None
rag_engine: Optional[HybridRAGEngine] = None
copilot_agent: Optional[CopilotAgent] = None


def _rebuild_rag_index() -> None:
    if rag_engine is not None:
        rag_engine.build_index(db.get_all_chunks())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global ml_hub, rag_engine, copilot_agent
    db.init_db()
    ml_hub = MLHub()
    rag_engine = HybridRAGEngine()
    _rebuild_rag_index()
    copilot_agent = CopilotAgent(ml_hub=ml_hub, rag_engine=rag_engine)
    yield


app = FastAPI(
    title="VaultMind AI",
    description="Local-First Multimodal Life & Study Copilot with Hybrid RAG and Cybersecurity Guardrails",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class NoteIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    auto_parse_receipt: bool = True


class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=4)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    use_ollama: bool = True


class ExpenseCreateRequest(BaseModel):
    merchant: str = Field(..., min_length=1, max_length=80)
    amount: float = Field(..., gt=0)
    category: Optional[str] = None
    expense_date: Optional[str] = None
    notes: str = ""


class ReminderCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    due_at: str = Field(..., min_length=2)
    priority: str = "medium"


class ReminderStatusRequest(BaseModel):
    status: str = Field(..., pattern="^(pending|done)$")


class FlashcardGenerateRequest(BaseModel):
    doc_id: Optional[int] = None
    topic: str = "Study Notes"
    count: int = Field(default=4, ge=1, le=10)
    use_ollama: bool = True


class FlashcardReviewRequest(BaseModel):
    quality: int = Field(..., ge=0, le=5)


class SecurityScanRequest(BaseModel):
    text: str = Field(..., min_length=1)


def _ingest_text_pipeline(
    title: str,
    source_type: str,
    chunks: List[Dict[str, Any]],
    full_text: str,
    page_count: int = 1,
    auto_parse_receipt: bool = True,
) -> Dict[str, Any]:
    assert ml_hub is not None
    sec = inspect_security(full_text, ml_hub)
    summary = sec.redacted_text[:220].replace("\n", " ").strip()
    doc_id = db.insert_document(
        title=title,
        source_type=source_type,
        page_count=page_count,
        pii_count=sec.pii_count,
        risk_label=sec.risk_label,
        risk_score=sec.risk_score,
        summary=summary,
        chunks=chunks,
    )
    _rebuild_rag_index()

    db.log_security_event(
        action=f"ingest:{source_type}",
        pii_types=sec.pii_types,
        pii_count=sec.pii_count,
        risk_label=sec.risk_label,
        risk_score=sec.risk_score,
        llm_routed_to=sec.recommended_route,
        preview=f"{title}: {summary[:100]}",
    )

    extracted_expense = None
    if auto_parse_receipt:
        receipt = parse_receipt_details(full_text, ml_hub)
        if receipt:
            exp_id = db.insert_expense(
                merchant=receipt["merchant"],
                amount=receipt["amount"],
                category=receipt["category"],
                confidence=receipt["confidence"],
                notes=f"Auto-extracted from {title}",
                doc_id=doc_id,
            )
            extracted_expense = {"id": exp_id, **receipt}

    return {
        "doc_id": doc_id,
        "title": title,
        "source_type": source_type,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "security": sec.to_dict(),
        "extracted_expense": extracted_expense,
    }


@app.get("/")
def serve_home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health_check():
    docs = db.list_documents()
    expenses = db.list_expenses()
    reminders = db.list_reminders(status="pending")
    due_cards = db.list_flashcards(due_only=True)
    all_cards = db.list_flashcards(due_only=False)
    total_spend = round(sum(float(e["amount"]) for e in expenses), 2)
    return {
        "status": "ok",
        "ollama": check_ollama_status(),
        "stats": {
            "documents": len(docs),
            "chunks": len(rag_engine.chunks) if rag_engine else 0,
            "expenses_count": len(expenses),
            "total_spend_inr": total_spend,
            "pending_reminders": len(reminders),
            "due_flashcards": len(due_cards),
            "total_flashcards": len(all_cards),
        },
    }


@app.post("/api/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    hint_text: str = Form(default=""),
    auto_parse_receipt: bool = Form(default=True),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "uploaded_file"
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        page_count, chunks = extract_pdf_pages(raw)
        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found in PDF.")
        full_text = "\n".join(c["content"] for c in chunks)
        return _ingest_text_pipeline(filename, "pdf", chunks, full_text, page_count, auto_parse_receipt)

    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        extracted = extract_image_text(raw, filename, hint_text=hint_text)
        chunks = chunk_text(extracted, page_num=1)
        return _ingest_text_pipeline(filename, "image", chunks, extracted, 1, auto_parse_receipt)

    # Plain text / markdown / csv / log
    decoded = raw.decode("utf-8", errors="replace")
    if hint_text.strip():
        decoded = f"{decoded}\n{hint_text.strip()}"
    chunks = chunk_text(decoded, page_num=1)
    if not chunks:
        raise HTTPException(status_code=400, detail="File has no readable text.")
    return _ingest_text_pipeline(filename, "note", chunks, decoded, 1, auto_parse_receipt)


@app.post("/api/ingest/note")
def ingest_note(req: NoteIngestRequest):
    chunks = chunk_text(req.content, page_num=1)
    if not chunks:
        raise HTTPException(status_code=400, detail="Note content is empty.")
    return _ingest_text_pipeline(req.title, "note", chunks, req.content, 1, req.auto_parse_receipt)


@app.post("/api/ingest/url")
def ingest_url(req: UrlIngestRequest):
    assert ml_hub is not None
    ok, err = _is_safe_public_url(req.url)
    if not ok:
        raise HTTPException(status_code=400, detail=err)

    url_sec = inspect_security(req.url, ml_hub)
    if url_sec.risk_label == "phishing_scam" and url_sec.risk_score >= 0.72:
        db.log_security_event(
            action="blocked_url_fetch",
            pii_types=url_sec.pii_types,
            pii_count=url_sec.pii_count,
            risk_label=url_sec.risk_label,
            risk_score=url_sec.risk_score,
            llm_routed_to="blocked_by_guardrail",
            preview=req.url,
        )
        raise HTTPException(
            status_code=403,
            detail={
                "message": "URL blocked by VaultMind Cybersecurity Guardrail (High Phishing Risk).",
                "security": url_sec.to_dict(),
            },
        )
    try:
        title, text = fetch_url_content(req.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {e}")

    chunks = chunk_text(text, page_num=1)
    return _ingest_text_pipeline(title, "url", chunks, text, 1, auto_parse_receipt=False)


@app.get("/api/documents")
def get_documents():
    return {"documents": db.list_documents()}


@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: int):
    if not db.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    _rebuild_rag_index()
    return {"deleted": True, "doc_id": doc_id}


@app.post("/api/copilot/chat")
def copilot_chat(req: ChatRequest):
    assert copilot_agent is not None
    return copilot_agent.handle_query(req.query, use_ollama=req.use_ollama)


@app.get("/api/copilot/history")
def copilot_history():
    return {"history": db.list_chat_history()}


@app.get("/api/expenses")
def get_expenses(category: Optional[str] = None):
    items = db.list_expenses(category=category)
    by_cat: Dict[str, float] = {}
    for e in items:
        by_cat[e["category"]] = round(by_cat.get(e["category"], 0.0) + float(e["amount"]), 2)
    return {
        "expenses": items,
        "total_inr": round(sum(float(e["amount"]) for e in items), 2),
        "by_category": by_cat,
    }


@app.post("/api/expenses")
def create_expense(req: ExpenseCreateRequest):
    assert ml_hub is not None
    if req.category:
        cat, conf = req.category, 1.0
    else:
        cat, conf = ml_hub.classify_expense(f"{req.merchant} {req.notes}")
    exp_id = db.insert_expense(
        merchant=req.merchant,
        amount=req.amount,
        category=cat,
        confidence=conf,
        expense_date=req.expense_date,
        notes=req.notes,
    )
    return {"id": exp_id, "merchant": req.merchant, "amount": req.amount, "category": cat, "confidence": conf}


@app.delete("/api/expenses/{expense_id}")
def remove_expense(expense_id: int):
    if not db.delete_expense(expense_id):
        raise HTTPException(status_code=404, detail="Expense not found.")
    return {"deleted": True}


@app.get("/api/expenses/export.csv")
def export_expenses_csv():
    items = db.list_expenses()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Date", "Merchant", "Category", "Amount (INR)", "Confidence", "Notes"])
    for e in items:
        writer.writerow([e["id"], e["expense_date"], e["merchant"], e["category"], e["amount"], e["confidence"], e["notes"]])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=vaultmind_expenses.csv"},
    )


@app.get("/api/reminders")
def get_reminders(status: Optional[str] = None):
    return {"reminders": db.list_reminders(status=status)}


@app.post("/api/reminders")
def create_reminder(req: ReminderCreateRequest):
    due = req.due_at if re_iso_check(req.due_at) else parse_due_datetime(req.due_at)
    rem_id = db.insert_reminder(title=req.title, due_at=due, priority=req.priority)
    return {"id": rem_id, "title": req.title, "due_at": due, "priority": req.priority, "status": "pending"}


def re_iso_check(val: str) -> bool:
    return len(val) >= 16 and val[4] == "-" and val[7] == "-"


@app.patch("/api/reminders/{reminder_id}")
def set_reminder_status(reminder_id: int, req: ReminderStatusRequest):
    if not db.update_reminder_status(reminder_id, req.status):
        raise HTTPException(status_code=404, detail="Reminder not found.")
    return {"updated": True, "id": reminder_id, "status": req.status}


@app.delete("/api/reminders/{reminder_id}")
def remove_reminder(reminder_id: int):
    if not db.delete_reminder(reminder_id):
        raise HTTPException(status_code=404, detail="Reminder not found.")
    return {"deleted": True}


@app.get("/api/flashcards")
def get_flashcards(due_only: bool = False):
    return {"flashcards": db.list_flashcards(due_only=due_only)}


@app.post("/api/flashcards/generate")
def generate_flashcards_endpoint(req: FlashcardGenerateRequest):
    chunks = db.get_document_chunks(req.doc_id) if req.doc_id else db.get_all_chunks()
    if not chunks:
        raise HTTPException(status_code=400, detail="No document chunks found to generate flashcards.")
    cards = generate_flashcards_from_chunks(chunks, topic=req.topic, count=req.count, use_ollama=req.use_ollama)
    ids = db.insert_flashcards(cards, doc_id=req.doc_id)
    return {"created": len(ids), "flashcards": db.list_flashcards()[: len(ids)]}


@app.post("/api/flashcards/{card_id}/review")
def review_flashcard(card_id: int, req: FlashcardReviewRequest):
    updated = db.review_flashcard_sm2(card_id, req.quality)
    if not updated:
        raise HTTPException(status_code=404, detail="Flashcard not found.")
    return {"flashcard": updated}


@app.post("/api/security/scan")
def security_scan(req: SecurityScanRequest):
    assert ml_hub is not None
    report = inspect_security(req.text, ml_hub)
    db.log_security_event(
        action="manual_security_scan",
        pii_types=report.pii_types,
        pii_count=report.pii_count,
        risk_label=report.risk_label,
        risk_score=report.risk_score,
        llm_routed_to=report.recommended_route,
        preview=report.redacted_text,
    )
    return report.to_dict()


@app.get("/api/security/logs")
def get_security_logs():
    return {"logs": db.list_security_logs()}


@app.get("/api/benchmarks")
def get_benchmarks():
    assert ml_hub is not None
    rag_path = ARTIFACTS_DIR / "rag_eval.json"
    if not rag_path.exists():
        rag_eval = run_rag_evaluation()
    else:
        with open(rag_path, "r", encoding="utf-8") as f:
            rag_eval = json.load(f)
    return {"ml_models": ml_hub.metrics, "rag_evaluation": rag_eval}


@app.post("/api/benchmarks/retrain")
def retrain_and_eval():
    assert ml_hub is not None
    ml_metrics = ml_hub.retrain()
    rag_eval = run_rag_evaluation()
    return {"ml_models": ml_metrics, "rag_evaluation": rag_eval}


@app.post("/api/demo/seed")
def seed_demo_workspace():
    """Populate VaultMind with a real multi-page PDF, receipt PNG, security test note, expenses, & flashcards."""
    assert ml_hub is not None
    created: Dict[str, Any] = {"documents": [], "expenses": 0, "reminders": 0, "flashcards": 0}

    # 1. Generate real 2-page PDF in memory using ReportLab
    pdf_buf = io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 740, "Operating Systems Unit 3 - Deadlocks & Scheduling")
    c.setFont("Helvetica", 11)
    c.drawString(50, 710, "1. Deadlock occurs when processes hold resources while waiting for others.")
    c.drawString(50, 690, "Four Coffman conditions: Mutual Exclusion, Hold and Wait, No Preemption, Circular Wait.")
    c.drawString(50, 670, "Banker's Algorithm checks for safe sequence before granting resource requests.")
    c.showPage()
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 740, "Page 2 - Virtual Memory & Paging")
    c.setFont("Helvetica", 11)
    c.drawString(50, 710, "Demand paging loads pages into RAM only when a page fault occurs.")
    c.drawString(50, 690, "LRU (Least Recently Used) page replacement evicts the oldest unused frame.")
    c.drawString(50, 670, "Thrashing happens when excessive paging drops CPU utilization sharply.")
    c.save()

    pages, pdf_chunks = extract_pdf_pages(pdf_buf.getvalue())
    pdf_res = _ingest_text_pipeline(
        "OS_Unit3_Lecture_Notes.pdf",
        "pdf",
        pdf_chunks,
        "\n".join(ch["content"] for ch in pdf_chunks),
        page_count=pages,
        auto_parse_receipt=False,
    )
    created["documents"].append(pdf_res["title"])

    # 2. Generate realistic UPI Receipt PNG & ingest
    img = Image.new("RGB", (520, 260), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    lines = [
        "SWIGGY FOOD DELIVERY - TAX INVOICE",
        "Paid via UPI: swiggy@okaxis",
        "Order #SWG-99412 | Paneer Bowl & Cold Coffee",
        "Grand Total Paid: Rs. 345.00",
    ]
    for i, line in enumerate(lines):
        draw.text((28, 30 + i * 42), line, fill=(20, 24, 35))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    receipt_text = extract_image_text(
        img_buf.getvalue(),
        "Swiggy_UPI_Receipt.png",
        hint_text="SWIGGY FOOD DELIVERY UPI Receipt Total Paid: Rs. 345.00",
    )
    rec_res = _ingest_text_pipeline(
        "Swiggy_UPI_Receipt.png",
        "image",
        chunk_text(receipt_text, page_num=1),
        receipt_text,
        page_count=1,
        auto_parse_receipt=True,
    )
    created["documents"].append(rec_res["title"])

    # 3. Security & PII Demo Note
    sec_note = (
        "Cloud Deployment & Personal Backup Note:\n"
        "API_KEY: sk-demo9928172635449102abcd\n"
        "Applicant PAN: ABCDE1234F | Aadhaar: 4912 8831 7720\n"
        "Warranty valid for 24 months on ThinkPad battery and motherboard."
    )
    sec_res = _ingest_text_pipeline(
        "Cloud_Keys_and_Warranty.txt",
        "note",
        chunk_text(sec_note, page_num=1),
        sec_note,
        page_count=1,
        auto_parse_receipt=False,
    )
    created["documents"].append(sec_res["title"])

    # 4. Seed diverse expenses & reminders if sparse
    sample_expenses = [
        ("Uber Auto to Campus", 145.0, "Transport"),
        ("Airtel Fiber Broadband", 799.0, "Bills & Utilities"),
        ("DBMS Complete Textbook", 620.0, "Education & Books"),
        ("Zomato Lunch Thali", 210.0, "Food & Dining"),
    ]
    for merch, amt, cat in sample_expenses:
        db.insert_expense(merchant=merch, amount=amt, category=cat, confidence=0.96, notes="Demo transaction")
        created["expenses"] += 1

    db.insert_reminder("Submit OS Deadlock Assignment", parse_due_datetime("tomorrow at 6 PM"), priority="high", source_doc_id=pdf_res["doc_id"])
    db.insert_reminder("Review 10 DBMS Flashcards", parse_due_datetime("today at 9 PM"), priority="medium")
    created["reminders"] = 2

    cards = generate_flashcards_from_chunks(pdf_chunks, topic="OS Unit 3", count=3, use_ollama=False)
    db.insert_flashcards(cards, doc_id=pdf_res["doc_id"])
    created["flashcards"] = len(cards)

    return {"seeded": True, **created}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
