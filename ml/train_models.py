"""Train and evaluate VaultMind AI local ML models.

Models trained and persisted to `ml/artifacts/`:
1. `intent_router.joblib`       - Natural language command & tool router
2. `expense_classifier.joblib`  - Receipt / UPI merchant category classifier
3. `risk_classifier.joblib`     - Cybersecurity phishing URL & scam SMS detector
4. `training_metrics.json`      - Accuracy, F1, CV score, and inference latency metrics
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.ml_features import SecurityFeatureExtractor

ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"


def _build_intent_dataset() -> Tuple[List[str], List[str]]:
    seeds: Dict[str, List[str]] = {
        "expense_query": [
            "how much did I spend on food this week",
            "total spending this month",
            "show my expense breakdown by category",
            "how much money went to uber and transport",
            "compare my food vs bills expenses",
            "what was my highest expense this month",
            "check monthly spend on dining and coffee",
            "how much have I spent so far",
            "summarize my recent receipts and transactions",
            "total bills paid in the last 30 days",
            "give me my spending report",
            "did I overspend on shopping this week",
        ],
        "expense_add": [
            "spent 240 on swiggy dinner",
            "paid rs 850 for electricity bill",
            "log 120 rs uber auto ride",
            "bought coffee for 95 rupees",
            "add expense 499 for airtel recharge",
            "paid 1200 for operating systems textbook",
            "spent 350 at apollo pharmacy",
            "zomato lunch order 310 inr",
            "paid 199 for spotify subscription",
            "metro card recharge 300 rs",
            "bought wireless mouse on amazon for 799",
            "dinner with friends 640 rupees",
        ],
        "reminder_add": [
            "remind me to submit OS assignment tomorrow at 6 PM",
            "set a reminder to pay electricity bill on Friday",
            "remind me to call mom at 8 PM tonight",
            "schedule a mock interview practice session tomorrow morning",
            "create reminder for cybersecurity lab viva next Monday",
            "don't let me forget to renew github student pack",
            "alert me in 2 hours to review flashcards",
            "add task finish resume update by 9 PM",
            "remind me about project submission deadline",
            "set alarm for placement test at 10 AM",
            "remind me to pay wifi bill tomorrow",
            "note down task prepare DBMS normalization notes tonight",
        ],
        "reminder_query": [
            "what reminders do I have today",
            "show my upcoming tasks and deadlines",
            "any pending reminders for this week",
            "list all my active to-do items",
            "what is due tomorrow",
            "show overdue or upcoming alerts",
            "check my schedule and reminders",
            "do I have any assignments due soon",
            "display my task queue",
            "what should I focus on next",
        ],
        "study_quiz": [
            "quiz me on operating systems notes",
            "generate flashcards from my lecture pdf",
            "test my knowledge on deadlock and paging",
            "create 5 practice MCQs from DBMS notes",
            "start spaced repetition review session",
            "give me study flashcards for computer networks",
            "ask me interview questions from my uploaded notes",
            "help me revise machine learning concepts",
            "practice quiz on SQL normalization",
            "review due flashcards now",
        ],
        "security_scan": [
            "is this link safe http://paytm-kyc-update.xyz",
            "check this sms for phishing or scam",
            "scan this text for leaked api keys or aadhaar",
            "analyze this suspicious whatsapp message",
            "is amaz0n-login.top a legitimate website",
            "check if this prompt contains sensitive PII or secrets",
            "detect phishing url in this email",
            "audit this document for passwords and tokens",
            "verify whether this bank otp link is fraudulent",
            "run security scan on my pasted text",
        ],
        "vault_qa": [
            "explain page 3 of my lecture pdf",
            "summarize the DBMS normalization notes I uploaded",
            "what does my warranty document say about replacement",
            "find definitions of virtual memory in my notes",
            "what are the key points from my uploaded PDF",
            "search my vault for TCP three-way handshake",
            "explain the clause in my rental agreement",
            "what did the professor say about scheduling algorithms",
            "find notes mentioning backpropagation",
            "answer from my documents what is BCNF",
        ],
    }

    prefixes = ["", "please ", "can you ", "hey vaultmind ", "quickly "]
    suffixes = ["", " please", " right now", " for me"]

    texts, labels = [], []
    for label, samples in seeds.items():
        for s in samples:
            texts.append(s)
            labels.append(label)
            for p in prefixes[1:3]:
                texts.append(f"{p}{s}")
                labels.append(label)
            for suf in suffixes[1:3]:
                texts.append(f"{s}{suf}")
                labels.append(label)
    return texts, labels


def _build_expense_dataset() -> Tuple[List[str], List[str]]:
    seeds: Dict[str, List[str]] = {
        "Food & Dining": [
            "swiggy food delivery", "zomato lunch order", "dominos pizza dinner",
            "chai point tea and snacks", "starbucks cold coffee", "bakery breakfast pastry",
            "college canteen lunch meal", "biryani paradise dinner", "mcdonalds burger fries",
            "kfc chicken bucket", "zepto groceries milk bread", "blinkit snacks and fruits",
            "bigbasket vegetables groceries", "restaurant dinner bill", "idli dosa breakfast",
        ],
        "Transport": [
            "uber auto ride", "ola cab to college", "rapido bike taxi", "chennai metro card recharge",
            "irctc train ticket booking", "redbus intercity bus ticket", "indian oil petrol pump fuel",
            "hp petrol station refill", "parking fee mall", "namma yatri auto fare",
            "airport cab drop", "toll plaza fastag recharge",
        ],
        "Bills & Utilities": [
            "tneb electricity bill payment", "bescom power bill", "airtel prepaid mobile recharge",
            "jio fiber broadband wifi bill", "act fibernet monthly internet", "indane cooking gas cylinder",
            "water supply utility bill", "postpaid phone bill", "dth tata play recharge",
            "hostel monthly rent and maintenance", "cloud server hosting bill",
        ],
        "Education & Books": [
            "operating systems textbook", "udemy python course purchase", "coursera machine learning fee",
            "college exam registration fee", "xerox printouts spiral binding notes",
            "notebook pens stationery shop", "gate preparation test series", "ieee paper membership",
            "kindle technical ebook", "coding bootcamp workshop fee", "lab record manual",
        ],
        "Shopping": [
            "amazon wireless mouse order", "flipkart usb c hub", "myntra cotton shirt",
            "ajio sneakers shoes", "decathlon backpack bag", "croma laptop charger",
            "meesho phone case", "reliance digital headphones", "ikea desk lamp",
            "watch strap replacement", "clothing store jeans",
        ],
        "Entertainment": [
            "bookmyshow movie tickets", "pvr cinemas popcorn and ticket", "spotify premium monthly",
            "netflix subscription renewal", "youtube premium plan", "steam pc game purchase",
            "concert live event pass", "bowling arcade gaming zone", "disney hotstar annual",
        ],
        "Health & Medical": [
            "apollo pharmacy tablets medicine", "medplus syrup and vitamins", "dental clinic checkup",
            "1mg blood test diagnostic", "practo doctor consultation", "eye clinic lens cleaning",
            "hospital lab report fee", "first aid bandage ointment", "gym monthly membership",
        ],
        "Transfers & Other": [
            "upi transfer to friend", "split dinner money returned", "atm cash withdrawal",
            "bank service charge", "courier speed post parcel", "laundry dry cleaning",
            "haircut salon grooming", "donation charity transfer", "miscellaneous petty cash",
        ],
    }

    amounts = ["95", "180", "249", "450", "899", "1250"]
    texts, labels = [], []
    rng = random.Random(42)
    for label, samples in seeds.items():
        for s in samples:
            texts.append(s)
            labels.append(label)
            for amt in rng.sample(amounts, 3):
                texts.append(f"paid rs {amt} for {s}")
                labels.append(label)
                texts.append(f"upi {s} inr {amt}")
                labels.append(label)
    return texts, labels


def _build_security_dataset() -> Tuple[List[str], List[str]]:
    safe_samples = [
        "https://docs.python.org/3/library/asyncio.html",
        "https://github.com/fastapi/fastapi",
        "https://scikit-learn.org/stable/modules/classes.html",
        "https://nptel.ac.in/courses/106105194",
        "https://www.hdfcbank.com/personal/pay/cards",
        "https://payments.google.com/receipt/view",
        "https://arxiv.org/abs/2307.09288",
        "Your Swiggy order #48291 has been delivered. Enjoy your meal!",
        "Reminder: B.Tech OS lab viva starts tomorrow at 10:00 AM in Block C.",
        "Meeting notes: Please review the pull request for the RAG pipeline before Friday.",
        "Your Airtel bill of Rs. 499 is paid via UPI. Thank you.",
        "Amazon.in: Your package containing USB-C cable will arrive by 8 PM today.",
        "IRCTC ticket confirmed PNR 4829104821 Train 12675 Kovai Express.",
        "GitHub security alert: Dependabot opened a PR in your repository.",
        "Lecture 4 summary: Deadlock requires mutual exclusion, hold and wait, no preemption, circular wait.",
        "https://ollama.com/library/llama3.2",
        "https://stackoverflow.com/questions/tagged/fastapi",
        "UPI AutoPay notice: Spotify Rs. 119 scheduled for next week.",
        "College placement cell: TCS NQT mock test link available on official portal.",
        "Electricity bill receipt generated successfully for consumer number 049281.",
    ]

    phish_samples = [
        "http://paytm-kyc-update.xyz/verify-now",
        "http://192.168.14.99/hdfc-netbanking-login.php",
        "https://amaz0n-prize-claim.top/win-iphone",
        "http://xn--pple-43d.com/icloud-unlock",
        "http://sbi-yono-alert.tk/update-pan-immediately",
        "https://netflix-billing-suspended.click/card-verify",
        "http://upi-cashback-reward.icu/claim?id=99182",
        "https://google-drive-share@evil-portal.work/login",
        "URGENT: Your SBI bank account will be blocked today! Update PAN & KYC immediately at http://sbi-kyc.xyz",
        "Congratulations! You won Rs 25,000 lottery cashback. Share OTP and click http://claim-upi.top now!",
        "Dear customer your electricity will be disconnected tonight. Call 9811002211 or pay via http://tneb-pay.tk",
        "PayPal alert: Account suspended due to unusual login. Verify CVV and PIN at https://paypa1-secure.buzz",
        "WhatsApp prize winner! Click http://wa-bonus-claim.ml to receive 50000 INR instantly!",
        "Your KYC expired! Send OTP 6 digit code immediately to avoid account freeze http://hdfc-verify-now.xyz",
        "Microsoft 365 password expires in 1 hour. Click here to retain access: http://login-m365-auth.work",
        "Amazon refund Rs 4,999 pending! Enter debit card PIN at http://amzn-refund.icu",
        "Job offer fee: Pay Rs 999 registration via http://103.44.12.8/tcs-offer-letter to confirm seat!",
        "Aadhaar verification failed! Update immediately at http://uidai-portal-check.top or SIM blocked in 2 hrs!",
        "Flipkart Big Billion lucky draw winner! Claim reward now http://f1ipkart-gift.click",
        "Courier customs duty unpaid Rs 150. Pay immediately to release parcel: http://indiapost-track.xyz",
    ]

    texts: List[str] = []
    labels: List[str] = []
    for s in safe_samples:
        texts.append(s)
        labels.append("safe")
        texts.append(f"check message: {s}")
        labels.append("safe")
    for s in phish_samples:
        texts.append(s)
        labels.append("phishing_scam")
        texts.append(f"fwd: {s} !!")
        labels.append("phishing_scam")
    return texts, labels


def _benchmark_latency(pipeline: Pipeline, sample_inputs: List[str]) -> float:
    start = time.perf_counter()
    for _ in range(5):
        pipeline.predict(sample_inputs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / (5 * len(sample_inputs)), 3)


def train_and_save_all() -> Dict[str, dict]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics: Dict[str, dict] = {}

    # 1. Intent Router
    X_int, y_int = _build_intent_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_int, y_int, test_size=0.22, random_state=42, stratify=y_int
    )
    intent_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("clf", LogisticRegression(max_iter=1500, C=4.0)),
    ])
    intent_pipe.fit(X_tr, y_tr)
    y_pred = intent_pipe.predict(X_te)
    cv_scores = cross_val_score(
        intent_pipe, X_int, y_int, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    )
    intent_pipe.fit(X_int, y_int)  # Refit on full data for production artifact
    joblib.dump(intent_pipe, ARTIFACTS_DIR / "intent_router.joblib")
    metrics["intent_router"] = {
        "model_type": "TF-IDF (1-2 ngrams) + LogisticRegression",
        "samples": len(X_int),
        "classes": sorted(set(y_int)),
        "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "cv_5fold_mean": round(float(np.mean(cv_scores)), 4),
        "avg_latency_ms": _benchmark_latency(intent_pipe, X_te[:10]),
    }

    # 2. Expense Category Classifier
    X_exp, y_exp = _build_expense_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_exp, y_exp, test_size=0.22, random_state=42, stratify=y_exp
    )
    expense_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("clf", LogisticRegression(max_iter=1500, C=3.5)),
    ])
    expense_pipe.fit(X_tr, y_tr)
    y_pred = expense_pipe.predict(X_te)
    cv_scores = cross_val_score(
        expense_pipe, X_exp, y_exp, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    )
    expense_pipe.fit(X_exp, y_exp)
    joblib.dump(expense_pipe, ARTIFACTS_DIR / "expense_classifier.joblib")
    metrics["expense_classifier"] = {
        "model_type": "TF-IDF (1-2 ngrams) + LogisticRegression",
        "samples": len(X_exp),
        "classes": sorted(set(y_exp)),
        "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "cv_5fold_mean": round(float(np.mean(cv_scores)), 4),
        "avg_latency_ms": _benchmark_latency(expense_pipe, X_te[:10]),
    }

    # 3. Cybersecurity Phishing & Scam Classifier
    X_sec, y_sec = _build_security_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sec, y_sec, test_size=0.25, random_state=42, stratify=y_sec
    )
    risk_pipe = Pipeline([
        (
            "features",
            FeatureUnion([
                ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
                ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                (
                    "structural",
                    Pipeline([
                        ("extract", SecurityFeatureExtractor()),
                        ("scale", StandardScaler()),
                    ]),
                ),
            ]),
        ),
        ("clf", LogisticRegression(max_iter=1500, C=2.5)),
    ])
    risk_pipe.fit(X_tr, y_tr)
    y_pred = risk_pipe.predict(X_te)
    cv_scores = cross_val_score(
        risk_pipe, X_sec, y_sec, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    )
    risk_pipe.fit(X_sec, y_sec)
    joblib.dump(risk_pipe, ARTIFACTS_DIR / "risk_classifier.joblib")
    metrics["risk_classifier"] = {
        "model_type": "FeatureUnion(Word+Char TF-IDF + 11 Structural Security Features) + LogisticRegression",
        "samples": len(X_sec),
        "classes": sorted(set(y_sec)),
        "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "cv_5fold_mean": round(float(np.mean(cv_scores)), 4),
        "avg_latency_ms": _benchmark_latency(risk_pipe, X_te[:10]),
        "detailed_report": classification_report(y_te, y_pred, output_dict=True),
    }

    with open(ARTIFACTS_DIR / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = train_and_save_all()
    print(json.dumps(results, indent=2))
