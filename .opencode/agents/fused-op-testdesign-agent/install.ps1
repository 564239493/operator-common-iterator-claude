# fused-op-testdesign-agent installer
# Usage: powershell -ExecutionPolicy Bypass -File install.ps1
# Actions:
#   1. Copy agent.md -> ~/.config/opencode/agents/fused-op-testdesign-agent.md
#   2. Copy scripts/*.py -> ~/.config/opencode/agents/fused-op-testdesign-agent-scripts/

$ErrorActionPreference = "Stop"

$srcDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$agentsDir = Join-Path $env:USERPROFILE ".config\opencode\agents"
$scriptsDst = Join-Path $agentsDir "fused-op-testdesign-agent-scripts"

if (-not (Test-Path $agentsDir)) {
    New-Item -ItemType Directory -Force -Path $agentsDir | Out-Null
}

# 1. Install agent definition
Copy-Item (Join-Path $srcDir "agent.md") `
          (Join-Path $agentsDir "fused-op-testdesign-agent.md") -Force
Write-Host "[OK] agent def -> $agentsDir\fused-op-testdesign-agent.md"

# 2. Install scripts
if (-not (Test-Path $scriptsDst)) {
    New-Item -ItemType Directory -Force -Path $scriptsDst | Out-Null
}
Copy-Item (Join-Path $srcDir "scripts\*.py") $scriptsDst -Force
Write-Host "[OK] scripts -> $scriptsDst"
Get-ChildItem $scriptsDst -Filter *.py | ForEach-Object { Write-Host "    - $($_.Name)" }

# 3. Dependency check
$pyOk = $true
try { python --version 2>&1 | Out-Null } catch { $pyOk = $false }
if ($pyOk) { Write-Host "[OK] python available" } else { Write-Warning "python NOT available, install Python 3.10+" }
if ($pyOk) {
    python -c "import openpyxl" 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { Write-Host "[OK] openpyxl available" }
    else { Write-Warning "openpyxl missing, run: pip install openpyxl" }
}

Write-Host ""
Write-Host "Done. Verify: 'opencode agent list' should contain fused-op-testdesign-agent"
Write-Host "Re-run this script after editing agent.md / scripts to sync."
