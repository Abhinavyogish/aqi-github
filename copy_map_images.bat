@echo off
setlocal
rem Copies map images and processed data from ..\Internship into this folder. Changes nothing in Internship.
set "SRC=%~dp0..\Internship"
set "DST=%~dp0."
set "D=aqi-dashboard\dashboard\data"
set "P=aqi-intern\data"
set "R=aqi-intern\reports\results"
set "OPT=/NFL /NDL /NJH /NJS"
if not exist "%SRC%\%D%\model\" goto missing
if not exist "%SRC%\%P%\processed\" goto missing
echo Copying about 240 MB...
robocopy "%SRC%\%D%\aod" "%DST%\%D%\aod" *.png %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\%D%\model" "%DST%\%D%\model" *.png %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\%P%\interim" "%DST%\%P%\interim" /E %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\%P%\processed" "%DST%\%P%\processed" /E %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\%P%\meta" "%DST%\%P%\meta" /E %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\%R%" "%DST%\%R%" *.parquet *.csv %OPT%
if errorlevel 8 goto failed
robocopy "%SRC%\aqi-dashboard\geo" "%DST%\aqi-dashboard\geo" *.geojson %OPT%
if errorlevel 8 goto failed
echo Done. Map images (expected 566, then 579):
dir /b "%DST%\%D%\aod\*.png" | find /c ".png"
dir /b "%DST%\%D%\model\*.png" | find /c ".png"
pause
exit /b 0
:missing
echo Could not find the project in "%SRC%".
pause
exit /b 1
:failed
echo Copy failed.
pause
exit /b 1
