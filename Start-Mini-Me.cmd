@echo off
setlocal
cd /d "%~dp0"
if not defined SFT_LOCAL set "SFT_LOCAL=%~dp0..\Mini-Me-Local\sft"
if not exist "%SFT_LOCAL%\.venv\Scripts\python.exe" (
  echo Missing local Python environment. Set SFT_LOCAL to the model folder.
  pause
  exit /b 1
)
if exist "%SFT_LOCAL%\qlora-v8\run.json" if exist "%SFT_LOCAL%\..\base-check\overlay\transformers\__init__.py" set "PYTHONPATH=%SFT_LOCAL%\..\base-check\overlay;%PYTHONPATH%"
"%SFT_LOCAL%\.venv\Scripts\python.exe" -B -X utf8 -m mini_me.demo --root "%SFT_LOCAL%" --open
if errorlevel 1 pause
