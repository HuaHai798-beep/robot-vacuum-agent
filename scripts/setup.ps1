# One-click setup: venv -> deps -> key check -> build vector index -> stats
$ErrorActionPreference = "Stop"
$root = if ($PSScriptRoot) { Split-Path $PSScriptRoot -Parent } else { (Get-Location).Path }
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "[1/4] creating venv ..."
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed" }
} else {
    Write-Host "[1/4] venv exists"
}

Write-Host "[2/4] installing dependencies ..."
& $python -m pip install -r requirements-api.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if (-not $env:DASHSCOPE_API_KEY) {
    throw "DASHSCOPE_API_KEY is missing: set it first (needed for embedding/rerank)."
}
if (-not $env:DEEPSEEK_API_KEY) {
    Write-Host "[warn] DEEPSEEK_API_KEY is missing: chat will fail, index build can continue."
}

Write-Host "[3/4] building vector index (first run may take a few minutes) ..."
& $python -m rag.vector_store
if ($LASTEXITCODE -ne 0) { throw "rag.vector_store failed" }

Write-Host "[4/4] index stats:"
$statsText = (& $python -m rag.vector_store --stats 2>&1 | Out-String)
Write-Host $statsText.Trim()
if ($statsText -match '块数:\s*0\b') {
    throw "index build produced 0 chunks: check DASHSCOPE_API_KEY and data files."
}

Write-Host ""
Write-Host "done. next: .\scripts\start_demo.ps1"
