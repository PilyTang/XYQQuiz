@echo off
setlocal
set "ROOT=%~dp0"
set "REPORT=%LOCALAPPDATA%\XYQQuiz\diagnostics\self-test-latest\run-%RANDOM%-%RANDOM%"
if not defined LOCALAPPDATA set "REPORT=%TEMP%\XYQQuiz\diagnostics\self-test-latest\run-%RANDOM%-%RANDOM%"
if not exist "%REPORT%" mkdir "%REPORT%"
> "%REPORT%\launch-result.txt" echo Executable: "%ROOT%XYQQuiz.exe"
>> "%REPORT%\launch-result.txt" echo Started: "%DATE% %TIME%"
start "" /wait "%ROOT%XYQQuiz.exe" --self-test --report-dir "%REPORT%"
set "RESULT=%ERRORLEVEL%"
>> "%REPORT%\launch-result.txt" echo Exit code: %RESULT%
for /f "delims=" %%F in ('dir /b /a-d /o-d "%REPORT%\self-test-*.html" 2^>nul') do (
  start "" "%REPORT%\%%F"
  goto :finished
)
echo No HTML report was generated. Startup logs: %LOCALAPPDATA%\XYQQuiz\startup-logs
echo Launch result: %REPORT%\launch-result.txt
:finished
if not "%RESULT%"=="0" echo Self-test failed with exit code %RESULT%.
pause
exit /b %RESULT%
