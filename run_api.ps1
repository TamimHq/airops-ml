# Start the AirOps ML API on Windows (PowerShell):   .\run_api.ps1
# First run installs dependencies; later runs start straight away.
Set-Location $PSScriptRoot
python -c "import airops, xgboost, fastapi" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing dependencies (first run only)..."
    python -m pip install -r requirements.txt
    python -m pip install -e . --no-deps
}
Write-Host "API docs: http://localhost:8000/docs"
python -m uvicorn api.main:app --reload
