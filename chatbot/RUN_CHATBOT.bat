@echo off
cd /d "%~dp0"
echo.
echo ============================================
call venv\Scripts\activate
streamlit run main.py --server.port 8501
pause
