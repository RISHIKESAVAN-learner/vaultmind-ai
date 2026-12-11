Set-Location $PSScriptRoot
Write-Host "Starting VaultMind AI on http://127.0.0.1:8811 ..." -ForegroundColor Cyan
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8811 --reload
