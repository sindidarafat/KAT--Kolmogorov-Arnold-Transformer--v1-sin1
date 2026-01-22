@echo off
REM Windows batch script to run arithmetic sequence experiment

echo ===============================================
echo KAT Arithmetic Sequence Experiment
echo ===============================================

python -m src.train.train_sequence --config configs/arithmetic.yaml

echo.
echo Experiment complete!
pause
