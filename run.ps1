# PDF OCR Pipeline — start modern web UI
$Python = "C:\Users\Nakul\anaconda3\python.exe"
$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

# Ensure data_cleaned exists
$null = New-Item -ItemType Directory -Path ".\data_cleaned" -Force

# Install dependencies if uvicorn is missing
& $Python -c "import uvicorn" 2>$null
if (-not $?) {
    Write-Host "Installing dependencies..."
    & $Python -m pip install -r requirements.txt
    if (-not $?) { Write-Error "pip install failed"; exit 1 }
}

# Run FastAPI with uvicorn
& $Python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
