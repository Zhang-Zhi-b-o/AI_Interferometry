@echo off
call "%~dp0app\start.bat" --demo %*
exit /b %errorlevel%
