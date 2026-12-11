"""Multimodal Ingestion & OCR Engine (PDF pages, Receipt/UPI Images, Web URLs, Notes)."""
from __future__ import annotations

import ipaddress
import io
import os
import re
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from PIL import Image
from pypdf import PdfReader

from backend.guardrails import redact_pii

AMOUNT_RE = re.compile(
    r"(?:rs\.?|inr|₹|\$)\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)",
    re.IGNORECASE,
)
TOTAL_LINE_RE = re.compile(
    r"(?:grand\s*total|total\s*paid|paid\s*to|amount\s*paid|total|bill\s*amount)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([0-9,]+(?:\.[0-9]{1,2})?)",
    re.IGNORECASE,
)


def chunk_text(text: str, page_num: int = 1, chunk_size: int = 650, overlap: int = 100) -> List[Dict[str, Any]]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: List[Dict[str, Any]] = []
    start = 0
    step = max(100, chunk_size - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            masked, _ = redact_pii(piece)
            chunks.append(
                {
                    "page_num": page_num,
                    "content": piece,
                    "redacted_content": masked,
                }
            )
        if start + chunk_size >= len(cleaned):
            break
        start += step
    return chunks


def extract_pdf_pages(file_bytes: bytes) -> Tuple[int, List[Dict[str, Any]]]:
    reader = PdfReader(io.BytesIO(file_bytes))
    all_chunks: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            all_chunks.extend(chunk_text(txt, page_num=idx))
    return len(reader.pages), all_chunks


def _windows_native_ocr(image_bytes: bytes) -> str:
    """Use Windows 10/11 built-in WinRT OCR when running on Windows without needing Tesseract."""
    if os.name != "nt":
        return ""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img.save(tmp_path, format="PNG")

        ps_script = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{tmp_path}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($engine -ne $null) {{
    $ocrResult = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    Write-Output $ocrResult.Text
}}
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        return ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return ""


def extract_image_text(file_bytes: bytes, filename: str, hint_text: str = "") -> str:
    """Extract text from uploaded receipt/screenshot using Windows OCR + image metadata/hint."""
    img = Image.open(io.BytesIO(file_bytes))
    meta_parts = [f"Image file: {filename} ({img.width}x{img.height} {img.format or 'IMG'})"]
    for k, v in (img.info or {}).items():
        if isinstance(v, (str, bytes)) and len(str(v)) < 500:
            meta_parts.append(f"{k}: {v}")

    ocr_text = _windows_native_ocr(file_bytes)
    combined = "\n".join(p for p in [ocr_text, hint_text.strip()] if p)
    if combined:
        return combined
    return "\n".join(meta_parts) + "\n(No selectable text detected in image; stored visual metadata.)"


def parse_receipt_details(text: str, ml_hub=None) -> Optional[Dict[str, Any]]:
    """Detect whether text represents a bill/UPI receipt and extract merchant, amount, category."""
    if not text:
        return None
    lower = text.lower()
    receipt_signals = any(
        kw in lower
        for kw in ("paid", "upi", "total", "receipt", "invoice", "bill", "swiggy", "zomato", "rs.", "inr", "₹", "transaction")
    )
    if not receipt_signals:
        return None

    amount: Optional[float] = None
    total_match = TOTAL_LINE_RE.search(text)
    if total_match:
        amount = float(total_match.group(1).replace(",", ""))
    else:
        amounts = [float(m.replace(",", "")) for m in AMOUNT_RE.findall(text)]
        if amounts:
            amount = max(amounts)

    if amount is None or amount <= 0:
        return None

    # Guess merchant from first meaningful line or paid-to phrase
    merchant = "Merchant / Receipt"
    paid_to = re.search(r"(?:paid\s+to|merchant|store|vendor)\s*[:\-]?\s*([A-Za-z0-9 &._-]{2,40})", text, re.IGNORECASE)
    if paid_to:
        merchant = paid_to.group(1).strip(" .:-")
    else:
        for line in text.splitlines():
            clean = line.strip()
            if 3 <= len(clean) <= 45 and not re.search(r"^\d+$", clean):
                merchant = clean
                break

    category = "Transfers & Other"
    confidence = 0.75
    if ml_hub is not None:
        category, confidence = ml_hub.classify_expense(f"{merchant} {text[:240]}")

    return {
        "merchant": merchant[:60],
        "amount": round(amount, 2),
        "category": category,
        "confidence": confidence,
    }


def _is_safe_public_url(url: str) -> Tuple[bool, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "Only http/https URLs are supported."
    host = parsed.hostname
    if not host:
        return False, "Invalid URL hostname."
    if host.lower() in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False, "Blocked SSRF: loopback addresses are not allowed."
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False, "Blocked SSRF: private network targets are not allowed."
    except Exception:
        pass
    return True, ""


def fetch_url_content(url: str) -> Tuple[str, str]:
    """Safely fetch and clean readable text from a public web page."""
    ok, err = _is_safe_public_url(url)
    if not ok:
        raise ValueError(err)

    with httpx.Client(timeout=10.0, follow_redirects=True, headers={"User-Agent": "VaultMindAI/1.0"}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = (soup.title.string.strip() if soup.title and soup.title.string else url)
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
        return title[:120], text[:30000]
