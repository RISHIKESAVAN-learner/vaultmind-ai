# VaultMind AI — Local-First Multimodal Life & Study Copilot

A full-stack, privacy-first AI workspace where you drop **PDF lecture notes, UPI/receipt screenshots, web links, and personal notes**, then interact via **chat, `Ctrl+K` command bar, or voice**—protected by a built-in **Cybersecurity PII Redaction & Phishing Guardrail**.

## Core Capabilities
1. **Multimodal Ingestion & Auto-Receipt Parsing**: Page-indexed PDF extraction (`pypdf`), Windows native WinRT OCR for receipt/UPI screenshots, safe SSRF/phishing-checked URL ingestion, and automatic merchant/amount/category extraction.
2. **Hybrid RAG with Page Citations**: Combines `BM25Okapi` lexical ranking + dense `TF-IDF/SVD` semantic similarity via **Reciprocal Rank Fusion (RRF)** (`p95 < 10ms`) with exact `[Document • Page X]` citations.
3. **3 Trained Local ML Models (`scikit-learn`)**:
   - **Intent & Tool Router** (`TF-IDF + LogisticRegression`)
   - **Expense Category Classifier** (`8 categories`)
   - **Cybersecurity Phishing & Scam Detector** (`FeatureUnion` of Word/Char n-grams + 11 structural URL/entropy/urgency features)
4. **Zero-Leakage Cybersecurity Guardrail**: Regex + Luhn validation masks **Aadhaar, PAN, UPI IDs, Cards, API Keys (`sk-`, `AIza`, `ghp_`), Passwords, Phones, and Emails** *before* prompts reach local Ollama (`llama3.2:latest`).
5. **Interactive Daily Workflows**:
   - **Expense Tracker** with interactive Canvas donut chart & CSV export
   - **Study Studio** with 3D-flip flashcards & **SM-2 Spaced Repetition**
   - **Smart Reminders** with natural-language deadline parsing (`"tomorrow at 6 PM"`)
   - **Voice & `Ctrl+K` Command Palette** (Web Speech API)

## Quick Start (Local)
```powershell
.\run_vaultmind.ps1
```
Then open **http://127.0.0.1:8811** and click **⚡ Load Demo Workspace**.

## Run Tests & Benchmarks
```powershell
.\.venv\Scripts\python.exe ml\train_models.py
.\.venv\Scripts\python.exe -m backend.eval_rag
.\.venv\Scripts\python.exe -m pytest -v
```

## Docker Deployment
```bash
docker compose up --build
```
