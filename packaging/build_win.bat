@echo off
rem Double-click or run from cmd: builds dist\FingerLaser\FingerLaser.exe (see build_win.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_win.ps1" %*
if errorlevel 1 pause
