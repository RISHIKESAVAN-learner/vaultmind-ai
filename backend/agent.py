"""Tool-calling Copilot Agent orchestrating ML router, Hybrid RAG, Expenses, Reminders, Flashcards & Security."""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from dateutil import parser as date_parser

from backend import database as db
from backend.guardrails import inspect_security
from backend.ml_hub import MLHub
from backend.ollama_client import generate_with_ollama
from backend.rag_engine import HybridRAGEngine


def parse_due_datetime(text: str, now: Optional[datetime] = None) -> str:
    """Parse natural-language due phrases like 'tomorrow at 6 PM' or 'in 2 hours'."""
    base = now or datetime.now()
    lower = text.lower()

    in_hours = re.search(r"in\s+(\d+)\s+hours?", lower)
    if in_hours:
        dt = base + timedelta(hours=int(in_hours.group(1)))
        return dt.strftime("%Y-%m-%d %H:%M")

    in_mins = re.search(r"in\s+(\d+)\s+min(?:ute)?s?", lower)
    if in_mins:
        dt = base + timedelta(minutes=int(in_mins.group(1)))
        return dt.strftime("%Y-%m-%d %H:%M")

    target_date = base.date()
    if "tomorrow" in lower:
        target_date = (base + timedelta(days=1)).date()
    elif "next week" in lower:
        target_date = (base + timedelta(days=7)).date()
    else:
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for idx, day_name in enumerate(weekdays):
            if day_name in lower:
                days_ahead = (idx - base.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                target_date = (base + timedelta(days=days_ahead)).date()
                break

    hour, minute = 18, 0
    time_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
    if time_match:
        h = int(time_match.group(1))
        m = int(time_match.group(2) or 0)
        ampm = time_match.group(3)
        if ampm == "pm" and h != 12:
            h += 12
        elif ampm == "am" and h == 12:
            h = 0
        hour, minute = h, m
    elif "morning" in lower:
        hour, minute = 9, 0
    elif "afternoon" in lower:
        hour, minute = 14, 0
    elif "evening" in lower or "tonight" in lower:
        hour, minute = 20, 0
    else:
        try:
            parsed = date_parser.parse(text, fuzzy=True, default=base)
            if parsed.date() != base.date() or parsed.hour != base.hour:
                return parsed.strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass

    return datetime.combine(target_date, datetime.min.time().replace(hour=hour, minute=minute)).strftime("%Y-%m-%d %H:%M")


def _extract_reminder_title(text: str) -> str:
    cleaned = re.sub(
        r"^(?:hey\s+vaultmind\s*,?\s*)?(?:please\s+)?(?:remind\s+me\s+to|set\s+(?:a\s+)?reminder\s+to|create\s+reminder\s+for|add\s+task|schedule)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:tomorrow|today|tonight|next\s+\w+|in\s+\d+\s+(?:hours?|minutes?))\b(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm))?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-")
    return (cleaned[:110] if cleaned else text.strip()[:110]).capitalize()


def _extract_expense_from_text(text: str, ml_hub: MLHub) -> Optional[Dict[str, Any]]:
    amt_match = re.search(
        r"(?:rs\.?|inr|₹)?\s*([0-9]+(?:,[0-9]{2,3})*(?:\.[0-9]{1,2})?)\s*(?:rs\.?|inr|rupees)?",
        text,
        re.IGNORECASE,
    )
    if not amt_match:
        return None
    amount = float(amt_match.group(1).replace(",", ""))
    if amount <= 0:
        return None

    merchant = text
    for pat in [
        r"(?:spent|paid|logged|log|add\s+expense)\s+(?:rs\.?|inr|₹)?\s*[0-9,.]+\s*(?:rs\.?|inr|rupees)?\s*(?:on|for|at|to)?\s*",
        r"(?:rs\.?|inr|₹)\s*[0-9,.]+",
        r"[0-9,.]+\s*(?:rs\.?|inr|rupees)",
    ]:
        merchant = re.sub(pat, " ", merchant, flags=re.IGNORECASE)
    merchant = re.sub(r"\s+", " ", merchant).strip(" .,-") or "Quick Expense"
    category, conf = ml_hub.classify_expense(text)
    return {"merchant": merchant[:50].title(), "amount": round(amount, 2), "category": category, "confidence": conf}


def generate_flashcards_from_chunks(chunks: List[Dict[str, Any]], topic: str = "Study Notes", count: int = 4, use_ollama: bool = True) -> List[Dict[str, str]]:
    if not chunks:
        return []
    combined = "\n".join(c["redacted_content"] for c in chunks[:5])

    if use_ollama:
        prompt = (
            f"Create {count} concise study flashcards as a JSON array of objects with keys "
            f"'question', 'answer', 'topic' based ONLY on these notes:\n\n{combined[:2400]}\n\n"
            f"Return ONLY valid JSON array."
        )
        raw = generate_with_ollama(prompt, timeout=16.0)
        if raw:
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    valid = [
                        {
                            "question": str(item["question"]).strip(),
                            "answer": str(item["answer"]).strip(),
                            "topic": str(item.get("topic") or topic).strip(),
                        }
                        for item in parsed
                        if isinstance(item, dict) and item.get("question") and item.get("answer")
                    ]
                    if valid:
                        return valid[:count]
                except Exception:
                    pass

    # Deterministic grounded fallback from key sentences
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", combined) if len(s.strip()) > 28]
    cards: List[Dict[str, str]] = []
    for idx, sent in enumerate(sentences[:count]):
        if ":" in sent and len(sent.split(":", 1)[0]) < 55:
            head, tail = sent.split(":", 1)
            q = f"What is {head.strip()}?"
            a = tail.strip()
        else:
            words = sent.split()
            anchor = " ".join(words[: min(5, len(words))])
            q = f"Explain the concept related to: '{anchor}...'"
            a = sent
        cards.append({"question": q, "answer": a, "topic": topic})
    return cards


class CopilotAgent:
    """Executes user queries across tools with security guardrails and RAG citations."""

    def __init__(self, ml_hub: MLHub, rag_engine: HybridRAGEngine) -> None:
        self.ml_hub = ml_hub
        self.rag_engine = rag_engine

    def _override_intent(self, text: str, predicted: str) -> str:
        lower = text.lower()
        if any(w in lower for w in ("http://", "https://", "phishing", "scam", "aadhaar", "api key", "redact", "is this link")):
            return "security_scan"
        if re.search(r"\bremind\s+me\b|\bset\s+(?:a\s+)?reminder\b|\balarm\b", lower):
            return "reminder_add"
        if re.search(r"\b(?:how\s+much|total\s+spend|spent\s+on|expense\s+breakdown|monthly\s+spend)\b", lower):
            return "expense_query"
        if re.search(r"\b(?:spent|paid|log\s+expense|add\s+expense)\b", lower) and re.search(r"\d+", lower):
            return "expense_add"
        if any(w in lower for w in ("quiz me", "flashcard", "test me", "revise", "mcq")):
            return "study_quiz"
        return predicted

    def handle_query(self, query: str, use_ollama: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        security = inspect_security(query, self.ml_hub)
        safe_query = security.redacted_text

        pred_intent, intent_conf, ml_ms = self.ml_hub.predict_intent(safe_query)
        intent = self._override_intent(safe_query, pred_intent)

        db.log_security_event(
            action=f"copilot:{intent}",
            pii_types=security.pii_types,
            pii_count=security.pii_count,
            risk_label=security.risk_label,
            risk_score=security.risk_score,
            llm_routed_to=security.recommended_route if use_ollama else "local_deterministic",
            preview=safe_query,
        )

        citations: List[Dict[str, Any]] = []
        action_taken: Optional[Dict[str, Any]] = None
        reply = ""

        if intent == "security_scan":
            risk_pct = round(security.risk_score * 100, 1)
            reasons = "; ".join(security.risk_reasons) if security.risk_reasons else "No suspicious structural indicators found."
            pii_msg = (
                f"Detected & redacted **{security.pii_count}** sensitive item(s) ({', '.join(security.pii_types)})."
                if security.pii_count
                else "No PII or secret tokens detected."
            )
            reply = (
                f"**Security Guardrail Report**\n"
                f"- **Risk Verdict:** `{security.risk_label.upper()}` ({risk_pct}% phishing/scam probability)\n"
                f"- **Signals:** {reasons}\n"
                f"- **PII & Secrets:** {pii_msg}\n"
                f"- **Safe Routing Policy:** `{security.recommended_route}`"
            )
            action_taken = {"type": "security_scan", "report": security.to_dict()}

        elif intent == "expense_add":
            parsed = _extract_expense_from_text(safe_query, self.ml_hub)
            if parsed:
                exp_id = db.insert_expense(
                    merchant=parsed["merchant"],
                    amount=parsed["amount"],
                    category=parsed["category"],
                    confidence=parsed["confidence"],
                    notes="Logged via Copilot command",
                )
                reply = (
                    f"Logged **₹{parsed['amount']:.2f}** for **{parsed['merchant']}** under "
                    f"**{parsed['category']}** (`{int(parsed['confidence'] * 100)}%` ML confidence)."
                )
                action_taken = {"type": "expense_added", "id": exp_id, **parsed}
            else:
                reply = "I detected an expense intent, but couldn't find an amount. Try: `Spent 240 on Swiggy dinner`."

        elif intent == "expense_query":
            expenses = db.list_expenses()
            if not expenses:
                reply = "No expenses logged yet. Upload a UPI/receipt screenshot or type `Spent 180 on Uber`."
            else:
                by_cat: Dict[str, float] = {}
                filter_cat = None
                for cat in ("food", "transport", "bills", "education", "shopping", "entertainment", "health"):
                    if cat in safe_query.lower():
                        filter_cat = cat
                        break
                total_all = 0.0
                filtered_total = 0.0
                for e in expenses:
                    amt = float(e["amount"])
                    total_all += amt
                    by_cat[e["category"]] = by_cat.get(e["category"], 0.0) + amt
                    if filter_cat and filter_cat in e["category"].lower():
                        filtered_total += amt
                top_cats = sorted(by_cat.items(), key=lambda x: x[1], reverse=True)
                breakdown = "\n".join(f"- **{c}:** ₹{v:,.2f}" for c, v in top_cats)
                if filter_cat:
                    reply = f"You spent **₹{filtered_total:,.2f}** on **{filter_cat.title()}** (across {len(expenses)} total entries totaling ₹{total_all:,.2f}).\n\n**Category Breakdown:**\n{breakdown}"
                else:
                    reply = f"**Total Spend Logged:** ₹{total_all:,.2f} across {len(expenses)} transactions.\n\n**Breakdown:**\n{breakdown}"
                action_taken = {"type": "expense_summary", "total": round(total_all, 2), "by_category": by_cat}

        elif intent == "reminder_add":
            due_at = parse_due_datetime(safe_query)
            title = _extract_reminder_title(safe_query)
            rem_id = db.insert_reminder(title=title, due_at=due_at, priority="high" if "urgent" in safe_query.lower() or "submit" in safe_query.lower() else "medium")
            reply = f"Reminder scheduled: **{title}** — due **{due_at}**."
            action_taken = {"type": "reminder_added", "id": rem_id, "title": title, "due_at": due_at}

        elif intent == "reminder_query":
            pending = db.list_reminders(status="pending")
            if not pending:
                reply = "You have zero pending reminders right now. Try: `Remind me to revise DBMS tomorrow at 7 PM`."
            else:
                lines = "\n".join(f"- **{r['title']}** (Due: `{r['due_at']}`, Priority: {r['priority']})" for r in pending[:8])
                reply = f"You have **{len(pending)} pending reminder(s)**:\n{lines}"
            action_taken = {"type": "reminder_list", "count": len(pending)}

        elif intent == "study_quiz":
            rag_res = self.rag_engine.search(safe_query, top_k=4)
            hits = rag_res["results"]
            if not hits:
                due_cards = db.list_flashcards(due_only=True)
                if due_cards:
                    reply = f"You have **{len(due_cards)} flashcards due** for spaced repetition! Open the **Study Studio** tab to review them—first card: *{due_cards[0]['question']}*"
                else:
                    reply = "Upload a lecture PDF or paste study notes first, then ask `Quiz me on my notes` to generate flashcards!"
            else:
                topic = hits[0]["doc_title"]
                cards = generate_flashcards_from_chunks(hits, topic=topic, count=3, use_ollama=use_ollama)
                if cards:
                    ids = db.insert_flashcards(cards, doc_id=hits[0]["doc_id"])
                    preview = "\n".join(f"{i+1}. **Q:** {c['question']}" for i, c in enumerate(cards))
                    reply = f"Generated **{len(cards)} spaced-repetition flashcards** from **{topic}** and added them to your Study Studio:\n\n{preview}"
                    action_taken = {"type": "flashcards_generated", "count": len(ids), "topic": topic}
                    citations = [
                        {
                            "doc_id": h["doc_id"],
                            "doc_title": h["doc_title"],
                            "page_num": h["page_num"],
                            "rrf_score": h["rrf_score"],
                            "snippet": h["redacted_content"][:220],
                        }
                        for h in hits[:3]
                    ]
                else:
                    reply = "Couldn't extract enough structured concepts from the matched chunks to build flashcards."

        else:  # vault_qa (Hybrid RAG + Grounded Citation Synthesis)
            rag_res = self.rag_engine.search(safe_query, top_k=4)
            hits = rag_res["results"]
            if not hits:
                reply = (
                    "Your vault doesn't have matching documents yet. Drop a PDF, receipt, or note in the left panel "
                    "(or click **Load Demo Workspace** to try sample notes, receipts, and phishing tests)."
                )
            else:
                citations = [
                    {
                        "doc_id": h["doc_id"],
                        "doc_title": h["doc_title"],
                        "page_num": h["page_num"],
                        "bm25_score": h["bm25_score"],
                        "vector_score": h["vector_score"],
                        "rrf_score": h["rrf_score"],
                        "snippet": h["redacted_content"][:240],
                    }
                    for h in hits
                ]
                context_block = "\n\n".join(
                    f"[{h['doc_title']} | Page {h['page_num']}]: {h['redacted_content']}"
                    for h in hits[:3]
                )
                llm_answer = None
                if use_ollama:
                    prompt = (
                        f"Answer the user question concisely using ONLY the retrieved vault excerpts below. "
                        f"Cite sources inline as [Doc Title, Page X]. Never fabricate facts.\n\n"
                        f"Question: {safe_query}\n\nExcerpts:\n{context_block}"
                    )
                    llm_answer = generate_with_ollama(prompt, timeout=16.0)

                if llm_answer:
                    reply = llm_answer
                else:
                    top = hits[0]
                    second = hits[1] if len(hits) > 1 else None
                    reply = (
                        f"**Grounded Answer (from [{top['doc_title']} • Page {top['page_num']}])**:\n"
                        f"{top['redacted_content']}"
                    )
                    if second and second["doc_id"] != top["doc_id"]:
                        reply += f"\n\n**Related Context ([{second['doc_title']} • Page {second['page_num']}])**:\n{second['redacted_content'][:220]}"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sec_dict = security.to_dict()
        db.save_chat_message("user", query, intent=intent, security=sec_dict)
        db.save_chat_message("assistant", reply, intent=intent, citations=citations, security=sec_dict, latency_ms=total_ms)

        return {
            "reply": reply,
            "intent": intent,
            "intent_confidence": intent_conf,
            "ml_routing_ms": ml_ms,
            "total_latency_ms": total_ms,
            "citations": citations,
            "security": sec_dict,
            "action_taken": action_taken,
        }
