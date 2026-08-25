@echo off
echo Starting FastAPI Backend for Real-Time Engagement ^& Campaign Optimization System...
echo API Docs will be at: http://localhost:8000/docs
echo.
"C:\Users\Sujato\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m uvicorn src.engagement.api.main:app --host 0.0.0.0 --port 8000 --reload
pause
