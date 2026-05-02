@echo off
echo Dang cho qua trinh xay dung do thi ASSISTments 2012 hoan tat...
:loop
findstr /C:"assist2012" results\tables\graph_statistics.csv >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 60 /nobreak >nul
    goto loop
)
echo Do thi da hoan tat! Tu dong chuyen sang huan luyen mo hinh DKT va GKT...
call d:\scientific_paper1\miniconda3\Scripts\activate.bat scientific_paper1
python -m src.experiments.run_overall
echo Hoan thanh huan luyen cac mo hinh co so!
