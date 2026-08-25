@echo off
echo Serving Vanilla Frontend on http://localhost:3000 ...
echo.
"C:\Users\Sujato\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m http.server 3000 --directory frontend
pause
