# PowerShell startup script for Document Intelligence Chatbot
Write-Host "Starting Document Intelligence Chatbot..." -ForegroundColor Green
Write-Host ""
Write-Host "The application will open in your browser at http://localhost:8501" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

Set-Location $PSScriptRoot
& ".\venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
