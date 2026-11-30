# Start demo server: fixed user + fixed memory dir
$ErrorActionPreference = "Stop"
try { chcp 65001 | Out-Null } catch {}
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$env:PYTHONIOENCODING = "utf-8"

$root = if ($PSScriptRoot) { Split-Path $PSScriptRoot -Parent } else { (Get-Location).Path }
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "venv not found: $python" }

$env:AGENT_USER_ID = "demo-a"
$env:AGENT_API_MEMORY_DIR = Join-Path $root ".agent_memory\demo25"

Write-Host "project: $root"
Write-Host "user:    $env:AGENT_USER_ID"
Write-Host "memory:  $env:AGENT_API_MEMORY_DIR"
Write-Host "docs:    http://127.0.0.1:8000/docs"

& $python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
