# Activate workspace-local Python & uv environment without touching global directories
$WorkspaceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:UV_PYTHON_INSTALL_DIR = Join-Path $WorkspaceRoot ".python"
$env:UV_CACHE_DIR = Join-Path $WorkspaceRoot ".uv_cache"
$env:UV_TOOL_DIR = Join-Path $WorkspaceRoot ".tools"
$env:HF_HOME = Join-Path $WorkspaceRoot ".cache\huggingface"
$env:TORCH_HOME = Join-Path $WorkspaceRoot ".cache\torch"

$ActivateScript = Join-Path $WorkspaceRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $ActivateScript) {
    & $ActivateScript
    Write-Host "Activated workspace environment: $WorkspaceRoot\.venv" -ForegroundColor Green
} else {
    Write-Warning "Virtual environment not found at $ActivateScript"
}
