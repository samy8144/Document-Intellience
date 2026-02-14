@echo off
REM Startup script for Document Intelligence Chatbot
echo Starting Document Intelligence Chatbot...
echo.
echo The application will open in your browser at http://localhost:8501
@echo off
taskkill /F /IM streamlit.exe /T >nul 2>&1
streamlit run main.py --server.port 8501headless true
