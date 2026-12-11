"""Local-first Ollama LLM client with deterministic grounded fallback."""
from __future__ import annotations

import os
from typing import Optional

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")


def check_ollama_status() -> dict:
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                models = [m.get("name", "") for m in r.json().get("models", [])]
                return {"online": True, "models": models, "active_model": OLLAMA_MODEL}
    except Exception:
        pass
    return {"online": False, "models": [], "active_model": OLLAMA_MODEL}


def generate_with_ollama(
    prompt: str,
    system: str = "You are VaultMind AI, a concise, accurate local-first personal study & life copilot.",
    timeout: float = 18.0,
) -> Optional[str]:
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "system": system,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 360},
                },
            )
            if resp.status_code == 200:
                text = resp.json().get("response", "").strip()
                return text or None
    except Exception:
        return None
    return None
