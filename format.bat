@echo off
cd /d "%~dp0"

clang-format -i include\numcxx.h tests\*.cpp

if errorlevel 1 exit /b 1

echo Formatting complete.