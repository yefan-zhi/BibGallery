@echo off
REM Run the BibGallery service in a console window.
cd /d "%~dp0.."
"C:\ProgramData\Anaconda3\envs\bibgallery\python.exe" server\run.py
pause
