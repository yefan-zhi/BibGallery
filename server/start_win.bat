@echo off
REM Run the BibGallery service in a console window.
cd /d "%~dp0.."
set "PY=%USERPROFILE%\.conda\envs\bibgallery314\python.exe"
if not exist "%PY%" set "PY=C:\ProgramData\Anaconda3\envs\bibgallery\python.exe"
"%PY%" server\run.py
pause
