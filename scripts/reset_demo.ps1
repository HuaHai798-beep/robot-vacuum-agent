# Reset demo memory (stop the server first: Ctrl+C)
$ErrorActionPreference = "Stop"
$root = if ($PSScriptRoot) { Split-Path $PSScriptRoot -Parent } else { (Get-Location).Path }
$dir = Join-Path $root ".agent_memory\demo25"
if (Test-Path $dir) {
    Remove-Item $dir -Recurse -Force
    Write-Host "cleared: $dir"
} else {
    Write-Host "not found: $dir"
}
